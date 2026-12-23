"""Load reviewed in-process ``type: extension`` skills through PluginAPI.

Extensions run inside Ouroboros, so imports are allowed only after a fresh
executable skill review, manifest permissions, and owner grants pass. All
registered surfaces are provider-safe namespaced and tracked per skill so
disable/reload can tear them down and purge modules cleanly.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import os
import pathlib
import sys
import threading
from contextlib import nullcontext
from typing import Any, Callable, Dict, List, Optional, Sequence

from ouroboros.contracts.plugin_api import (
    ExtensionRegistrationError,
    ExecutionMode,
    FORBIDDEN_SKILL_SETTINGS,  # noqa: F401
    VALID_EXTENSION_PERMISSIONS,  # noqa: F401
    VALID_EXTENSION_ROUTE_METHODS,  # noqa: F401
    available_capabilities,  # noqa: F401
    capability_available,  # noqa: F401
)
from ouroboros.deployment_extensions import change_refusal, discloses_failure, failure_words
from ouroboros.event_bus import get_global_event_bus
from ouroboros.extension_contributions import stage_contributions
from ouroboros.extension_companion import CompanionDescriptor, get_global_supervisor, is_server_process  # noqa: F401
from ouroboros.extension_ui_validation import (
    _assert_ws_message_type,  # noqa: F401
    WIDGET_FRAME_MAX_HEIGHT,  # noqa: F401
    WIDGET_FRAME_MIN_HEIGHT,  # noqa: F401
    validate_settings_schema as _validate_settings_schema,  # noqa: F401
    validate_ui_render as _validate_ui_render,  # noqa: F401
)
from ouroboros.extension_isolated_deps import _isolated_python_site_dirs, async_isolated_site_dirs_scope, invalidate_import_caches, isolated_site_dirs_scope, is_skill_cache_path  # noqa: F401
from ouroboros.extension_child_catalog import (
    _out_of_process_handler_proxy,  # noqa: F401
    _stage_out_of_process_surfaces,
    _validate_child_catalog_namespace,  # noqa: F401
    _validate_child_route_descriptor,  # noqa: F401
    _validate_child_settings_descriptor,  # noqa: F401
    _validate_child_tool_descriptor,  # noqa: F401
    _validate_child_ui_descriptor,  # noqa: F401
    _validate_child_ws_descriptor,  # noqa: F401
)
from ouroboros.extension_import_staging import (
    _IMPORT_SWEEP_GRACE_SEC,  # noqa: F401
    _module_key,
    _plugin_entry_path,
    _purge_extension_bytecode,  # noqa: F401
    _stage_extension_import_tree,
    _sweep_stale_extension_imports,
    extension_import_identity,
    release_extension_import_tree,
)
from ouroboros.extension_liveness import (
    _apply_deps_block,  # noqa: F401
    _apply_durable_extension_health,  # noqa: F401
    _deps_block_reason,
    _extension_runtime_state,
    _observe_retained_companions,
    _publication_facts,
    _revert_enabled_after_load_error,
    is_extension_live,  # noqa: F401
    runtime_state_for_loaded_skill,  # noqa: F401
    runtime_state_for_skill_name,
)
from ouroboros.extension_plugin_api import (
    ExtensionStaleRecoveryError,
    PluginAPIImpl,
    _reject_extension_child_side_effect,  # noqa: F401
    current_execution_mode,
    mint_skill_token,  # noqa: F401
    set_ws_broadcaster,  # noqa: F401
)
from ouroboros.extension_reconcile_queue import announce_extension_state_change as _announce_extension_state_change
from ouroboros.extension_reconcile_queue import remember_activation_deferral
from ouroboros.extension_registry_state import (
    # The one-lock live reads stay importable as ``extension_loader.<name>`` (gateway/widgets.py,
    # gateway/extensions.py, extension_process_runner.py, skill_lifecycle_actions.py, tests);
    # their bodies belong to the module that owns ``_ui_tabs``/``_extensions`` and the surface maps.
    list_companion_names,  # noqa: F401 — facade re-export (extraction contract)
    companion_process_names,
    list_routes,  # noqa: F401 — facade re-export (extraction contract)
    list_ws_handlers,  # noqa: F401 — facade re-export (extraction contract)
    live_module_sources,  # noqa: F401 — facade re-export (extraction contract)
    live_widget_projection,  # noqa: F401 — facade re-export (extraction contract)
    snapshot,  # noqa: F401 — facade re-export (extraction contract)
    _ExtensionLoadFailure,  # noqa: F401 — facade re-export (extraction contract)
    _ExtensionRegistrations,  # noqa: F401 — facade re-export (extraction contract)
    _PluginAPIConfig,
    _extension_modules,
    _extensions,
    _lifecycle_lock_for,
    _lifecycle_locks,  # noqa: F401
    _load_failures,
    record_load_failure,
    _lock,
    _record_companion_name,  # noqa: F401
    _routes,  # noqa: F401 — facade re-export (extraction contract)
    SURFACE_KINDS,
    realtime_load_refusal,
    skill_use_lease,
    _settings_sections,  # noqa: F401 — facade re-export (extraction contract)
    _tools,  # noqa: F401 — facade re-export (extraction contract)
    _ui_tabs,  # noqa: F401 — facade re-export (extraction contract)
    _unloading,
    _ws_handlers,  # noqa: F401 — facade re-export (extraction contract)
    extension_generation_digest,  # noqa: F401 — ABI-9 dispatch-provenance API
    get_tool_stamped as _registry_get_tool_stamped,
)
from ouroboros.extension_surface_names import (
    _EXTENSION_NAME_PREFIX,  # noqa: F401
    _EXTENSION_NAME_RE,  # noqa: F401
    _EXTENSION_SHORT_MAX,  # noqa: F401
    _EXTENSION_SKILL_TOKEN_MAX,  # noqa: F401
    _assert_namespace_path,  # noqa: F401
    _assert_tool_name,  # noqa: F401
    _extension_skill_token,  # noqa: F401
    _widget_geometry_from_render,  # noqa: F401
    _widget_span_from_render,  # noqa: F401
    extension_name_prefix,  # noqa: F401
    extension_surface_name,  # noqa: F401
    parse_extension_surface_name,  # noqa: F401
)
from ouroboros.skill_loader import _SKILL_DIR_CACHE_NAMES, _sanitize_skill_name, LoadedSkill, SkillPayloadUnreadable, compute_content_hash, discover_skills, discover_selected_skill_candidates, discover_skill_identity, find_skill, grant_status_for_skill, requested_core_setting_keys, skill_conflict_status, skill_review_gate, skill_state_dir, skill_state_dir_path  # noqa: F401
from ouroboros.skill_loader import _skill_location_inventory

log = logging.getLogger(__name__)


def _publish_out_of_process_registration(
    skill: LoadedSkill,
    *,
    catalog: Dict[str, Any],
    drive_root: pathlib.Path | None = None,
    state_dir: pathlib.Path,
    settings_reader: Callable[[], Dict[str, Any]],
    granted_keys: Sequence[str],
    dependency_site_dirs_enabled: bool,
    current_hash: str | None = None,
    expected_generation: str | None = None,
    plugin_api_generation: str = "",
    repo_path: str | None = None, runtime_identity: str = "",
) -> list[str]:
    """Publish an out-of-process extension's catalog as ONE staged snapshot.

    ABI-9 (staged protocol): the initial load (``current_hash`` given) stages
    the child catalog's proxy surfaces AND its declared companion spawns on
    one snapshot and publishes them in a single validate -> SWAP -> attach
    transaction — no partially published extension exists between two
    transactions. The one structurally LATER publication — server-side
    companion recovery via ``ensure_companions_running`` — is GENERATION-
    BOUND (``expected_generation``): it publishes only onto the still-live
    bundle whose generation the caller observed, re-stamping every already-
    published descriptor with the freshly minted digest; a vanished bundle or
    a different generation is a typed ``ExtensionStaleRecoveryError`` refusal
    with zero effects — recovery requires a pre-existing live bundle and can
    never create one, so a completed unload/reload is never resurrected. ANY
    OTHER failure — a refused validation (published nothing) or a post-swap
    attach failure (published, must not stay half-alive) — routes through the
    standard dispose+unload path, generation-bound on the recovery form.

    Cataloged companion names are re-validated against the reviewed manifest
    at the host trust boundary before any process is started; the host is the
    server process, so it owns the supervisor and reuses the in-process
    ``register_companion_process`` descriptor build.
    """
    if (current_hash is None) == (expected_generation is None):
        raise ExtensionRegistrationError(
            "out-of-process publication must be exactly one of: initial load "
            "(current_hash) or generation-bound recovery (expected_generation)"
        )
    names = [str(n).strip() for n in (catalog.get("companions") or []) if str(n).strip()]
    declared = {
        str(item.get("name") or "").strip()
        for item in (skill.manifest.companion_processes or [])
        if isinstance(item, dict) and str(item.get("name") or "").strip()
    }
    from ouroboros.contracts.plugin_api import negotiate_plugin_api

    negotiation = negotiate_plugin_api(skill.manifest)
    if not negotiation.ok:
        raise ExtensionRegistrationError(
            f"PluginAPI negotiation refused: {negotiation.error}"
        )
    api = PluginAPIImpl(_PluginAPIConfig(
        skill_name=skill.name,
        permissions=list(skill.manifest.permissions or []),
        env_allowlist=list(skill.manifest.env_from_settings or []),
        state_dir=state_dir,
        settings_reader=settings_reader,
        drive_root=(drive_root or state_dir.parents[2]),
        granted_keys=list(granted_keys),
        subscribe_events=list(getattr(skill.manifest, "subscribe_events", []) or []),
        companion_processes=list(getattr(skill.manifest, "companion_processes", []) or []),
        skill_dir=skill.skill_dir,
        runtime_skill_dir=skill.skill_dir,
        dependency_site_dirs_enabled=dependency_site_dirs_enabled,
        plugin_api_generation=plugin_api_generation or negotiation.generation,
        loaded_skill=skill,
    ))
    try:
        _stage_out_of_process_surfaces(api, skill, catalog)
        if current_hash is not None:
            stage_contributions(api, skill, current_hash)
        for name in names:
            if name not in declared:
                raise ExtensionRegistrationError(
                    f"out-of-process companion {name!r} escaped manifest.companion_processes"
                )
            api.register_companion_process(name)
        return api._publish_registrations(
            content_hash=current_hash,
            skill_dir=str(skill.skill_dir.resolve()) if current_hash is not None else None,
            import_root=None,
            require_live_generation=expected_generation, repo_path=repo_path, runtime_identity=runtime_identity,
        )
    except ExtensionStaleRecoveryError:
        # Typed stale-recovery refusal: nothing was published; disposing by
        # skill name here would unload a newer publication — refuse only.
        api._abort_registration()
        raise
    except Exception:
        # A refused validation published nothing (abort discards the staged
        # snapshot); a post-swap attach failure DID publish. Both route
        # through the standard dispose+unload path — generation-bound on the
        # recovery form, so only the publication this call itself swapped in
        # (or validated against) is ever reaped, never a newer one.
        api._abort_registration()
        unload_extension(
            skill.name,
            expected_generation=(
                None if expected_generation is None
                else (api._published_generation or expected_generation)
            ),
        )
        raise


def _run_unload_callback(skill_name: str, callback: Callable[[], Any], timeout_sec: float = 2.0) -> None:
    errors: list[BaseException] = []

    def runner() -> None:
        try:
            callback()
        except BaseException as exc:  # pragma: no cover - surfaced via log
            errors.append(exc)

    thread = threading.Thread(target=runner, name=f"ouroboros-ext-unload-{skill_name}", daemon=True)
    thread.start()
    thread.join(timeout=timeout_sec)
    if thread.is_alive():
        log.warning("extension %s unload callback timed out after %.1fs", skill_name, timeout_sec)
        return
    if errors:
        exc = errors[0]
        log.warning("extension %s unload callback failed: %s", skill_name, failure_words(skill_name, exc),
                    exc_info=(type(exc), exc, exc.__traceback__) if discloses_failure(skill_name) else False)


def _finalize_extension_reconcile(
    state: Dict[str, Any],
    drive_root: pathlib.Path,
    skill: LoadedSkill | None,
    *,
    reason: str,
    health_stamp: tuple[str, str] | None = None,
) -> None:
    """Announce and record every reconcile exit, not only reload_all. The queue selects a worker request (its
    asynchronous, fail-soft receipt is ``server_reconcile``) or the server's generation publication (unreported).
    Record health from this exit, except when a held publication cannot be placed in the chosen directory (another
    folder's, a shared name or none). ``health_stamp`` shares the sweep's one version/SHA read.
    """
    skill_name = state["skill"]
    announced = _announce_extension_state_change(drive_root, skill_name, reason=reason)
    state["process"] = "server" if is_server_process() else "worker"
    state["server_reconcile"] = announced if announced in ("requested", "request_failed") else ""
    from ouroboros.extension_health import record_health_for_runtime_state

    companions, directory, foreign = _publication_facts(skill_name, skill, settled=True)  # foreign: nothing written
    record_health_for_runtime_state(drive_root, skill_name, state, stamp=health_stamp, companions=companions,
                                    skill_dir=directory, foreign=foreign,
                                    observe_retained=lambda: _observe_retained_companions(state, skill))
    if reason == "loaded" and state["process"] == "server":  # a setup card waiting for this skill to serve posts now
        from ouroboros.onboarding_connections import settle_later

        settle_later(drive_root)


def _deactivate_extension(state, drive_root, skill, health_stamp):
    name, reason, present = state["skill"], state["reason"], state.get("loaded_present")
    if present:
        unload_extension(name)
    state.update(action="extension_unloaded" if present else "extension_inactive", live_loaded=False,
                 loaded_present=False)
    _finalize_extension_reconcile(state, drive_root, skill, health_stamp=health_stamp,
                                  reason=reason if reason in {"missing", "not_extension"} else "desired_disabled")
    return state


def reconcile_extension(
    skill_name: str,
    drive_root: pathlib.Path,
    settings_reader: Callable[[], Dict[str, Any]],
    *,
    repo_path: str | None = None,
    skills: Optional[List[LoadedSkill]] = None,
    selected_skill: LoadedSkill | None = None,
    retry_load_error: bool = False,
    revert_enabled_on_error: bool = False,
    health_stamp: tuple[str, str] | None = None,
    _activation_revision: tuple[int, ...] | None = None,
) -> Dict[str, Any]:
    """Reconcile one extension's desired and actual live state.

    ``revert_enabled_on_error`` is set by enable paths so that a failed
    out-of-process catalog/register dry-run reverts the persisted enabled flag.
    """
    from ouroboros.skill_install_record import activation_blocks_setup, activation_directory_revision

    lease = skill_use_lease(drive_root, skill_name, reuse_owned_replacement=True)
    with _lifecycle_lock_for(skill_name), lease as refusal:
        from ouroboros.config import get_skills_repo_path

        if refusal or activation_blocks_setup(drive_root, skill_name):
            from ouroboros.skill_lifecycle_actions import owner_switch

            if owner_switch(drive_root, skill_name) == "off" and not change_refusal(skill_name, "disable"):
                # Off tears down the incumbent even while we cannot resolve the staged installation.
                with _lock:
                    incumbent = _extensions.get(skill_name)
                return _deactivate_extension(dict(skill=skill_name, reason="disabled", enabled=False, desired_live=False,
                                                  loaded_present=incumbent is not None, loaded_matches_current=False),
                                             drive_root, incumbent.loaded_skill if incumbent else None, health_stamp)
            remember_activation_deferral(drive_root, skill_name)
            return dict(skill=skill_name, desired_live=False, action="extension_reload_pending", reason="activation_unsettled")
        if _activation_revision is not None and _activation_revision != activation_directory_revision(drive_root):
            skills = None  # the bulk discovery preceded this name's lease
        resolved_repo_path = get_skills_repo_path() if repo_path is None else repo_path
        locations = None if skills is not None else _skill_location_inventory(drive_root, repo_path=resolved_repo_path)
        peers = list(skills) if skills is not None else discover_skill_identity(
            drive_root, skill_name, repo_path=resolved_repo_path, locations=locations
        )
        if selected_skill is not None:
            peers = [item for item in peers if item.name != selected_skill.name]
            peers.append(selected_skill)
        safe_name = _sanitize_skill_name(skill_name)
        # The subject resolved for THIS reconcile IS the selected authority:
        # letting the liveness read re-resolve it would hash the same payload a
        # second time inside one request without making anything fresher.
        subject = selected_skill or next((item for item in peers if item.name == safe_name), None)
        if _activation_revision is not None and subject is not None:
            _sweep_stale_extension_imports(drive_root, skill_name, current=subject)

        def read_state(*, fresh: bool = False) -> Dict[str, Any]:
            return runtime_state_for_skill_name(
                skill_name, drive_root, repo_path=resolved_repo_path, skills=peers if skills is not None else None,
                selected_skill=None if fresh else subject, locations=None if fresh else locations,
            )

        state = read_state()
        if retry_load_error and state.get("reason") == "load_error" and not state.get("live_loaded"):
            with _lock:
                _load_failures.pop(skill_name, None)
            state = read_state()
        elif state.get("reason") == "load_error" and not state.get("loaded_present"):
            state["action"] = "extension_load_error"
            _revert_enabled_after_load_error(revert_enabled_on_error, drive_root, skill_name, state)
            _finalize_extension_reconcile(state, drive_root, subject, reason="reconcile_load_error", health_stamp=health_stamp)
            return state
        loaded_present, was_live = state.get("loaded_present"), state.get("live_loaded")
        granted = frozenset((state.get("grant_status") or {}).get("granted_keys") or [])
        with _lock:
            bundle = _extensions.get(skill_name)
            for api in bundle.api_instances if bundle and "grant_status" in state else ():
                api._granted_upper = api._granted_upper & granted  # narrow before every exit below
        if was_live and subject is not None:
            if bundle and bundle.runtime_identity:
                was_live = bundle.runtime_identity == extension_import_identity(subject)
            if was_live and bundle and "grant_status" in state:  # a grown grant reloads
                was_live = all(api._granted_upper == granted for api in bundle.api_instances)
            if was_live and bundle and bundle.catalog_identity is not None:
                from ouroboros.extension_process_runner import extension_catalog_identity
                was_live = bundle.catalog_identity == extension_catalog_identity(subject, drive_root, settings_reader)
        if (state.get("reason") != "disabled" and not (was_live and state.get("desired_live"))
                and (refusal := realtime_load_refusal(skill_name))):
            # Keep the old publication; reconcile retries after the call (not a load failure).
            state.update(reason=refusal, action="extension_reload_pending")
            _finalize_extension_reconcile(state, drive_root, subject, reason=refusal, health_stamp=health_stamp)
            return state
        if not state.get("desired_live"):
            return _deactivate_extension(state, drive_root, subject, health_stamp)

        if was_live:
            state["action"] = "extension_already_live"
            if is_server_process():
                if (names := companion_process_names(bundle)) and (supervisor := get_global_supervisor()):
                    supervisor.repair_host_service_bindings(drive_root, subject, names)
                companions = ensure_companions_running(
                    skill_name, drive_root, settings_reader, repo_path=repo_path, selected_skill=selected_skill,
                    return_disposed_state=True,
                )
                if (companions or {}).get("action") == "extension_load_error":
                    _revert_enabled_after_load_error(revert_enabled_on_error, drive_root, skill_name, companions)
                    return companions  # the failed publication was finalized once at the recovery boundary
                state["companions"] = companions
            _finalize_extension_reconcile(state, drive_root, subject, reason="already_live", health_stamp=health_stamp)
            return state

        if loaded_present:
            unload_extension(skill_name)
        try:
            err = load_extension(
                subject,
                settings_reader,
                drive_root=drive_root,
                skills=skills if skills is not None else None,
                repo_path=resolved_repo_path,
            )
        except Exception as exc:  # an unexpected raise must still revert enable + record
            log.error("extension %s reconcile load raised", skill_name, exc_info=discloses_failure(skill_name))
            err = f"skill {skill_name!r} load failure: {failure_words(skill_name, exc)}"
        if err:
            record_load_failure(skill_name, subject, err)
            state.update(reason="load_error", load_error=err, action="extension_load_error",
                         live_loaded=False, loaded_present=False, loaded_matches_current=False)
            state.pop("companion_failed", None)  # the failed fresh load publishes none; old companion health is not its error
            _revert_enabled_after_load_error(revert_enabled_on_error, drive_root, skill_name, state)
            _finalize_extension_reconcile(state, drive_root, subject, reason="load_error", health_stamp=health_stamp)
            return state
        refreshed = read_state(fresh=True)
        refreshed["action"] = "extension_loaded"
        _finalize_extension_reconcile(refreshed, drive_root, subject, reason="loaded", health_stamp=health_stamp)
        return refreshed


def ensure_companions_running(
    skill_name: str,
    drive_root: pathlib.Path,
    settings_reader: Callable[[], Dict[str, Any]],
    *,
    repo_path: str | None = None,
    selected_skill: LoadedSkill | None = None,
    return_disposed_state: bool = False,
) -> Dict[str, Any]:
    """Reconcile companions already registered by a live bundle, including in the loader's ``was_live`` path.
    The server starts missing companions and stops those disabled in saved state. A failed start raises its
    original error unless the caller requests the finalized load-error state of a disposed publication;
    the health write may still have failed.
    """
    if not is_server_process():
        return {"action": "not_server", "started": [], "missing": []}
    from ouroboros.skill_install_record import activation_blocks_setup

    supervisor = get_global_supervisor()
    if activation_blocks_setup(drive_root, skill_name):
        from ouroboros.skill_lifecycle_actions import owner_switch

        with _lifecycle_lock_for(skill_name):
            if supervisor is not None and owner_switch(drive_root, skill_name) == "off" and not change_refusal(skill_name, "disable"):
                supervisor.stop_skill(skill_name)  # also covers a retained companion whose bundle was removed
                return {"action": "stopped_disabled", "started": [], "missing": []}
        return {"action": "activation_unsettled", "started": [], "missing": []}
    if supervisor is None:
        return {"action": "no_supervisor", "started": [], "missing": []}

    drive_root = pathlib.Path(drive_root)
    state = runtime_state_for_skill_name(
        skill_name, drive_root, repo_path=repo_path,
    )
    if not state.get("desired_live"):
        supervisor.stop_skill(skill_name)
        return {"action": "stopped_disabled", "started": [], "missing": []}
    if not state.get("live_loaded"):
        return {"action": "not_live", "started": [], "missing": []}

    with _lock:
        bundle = _extensions.get(skill_name)
        names = companion_process_names(bundle)
        observed_generation = str(bundle.generation_digest or "") if bundle is not None else ""
    if not names:
        return {"action": "no_registered_companions", "started": [], "missing": []}

    # A retained failed start / unconfirmed stop is owned but not running: never
    # report it as already running, and publish nothing until its death settles it.
    missing, retained = supervisor.companion_ownership(skill_name, names)
    from ouroboros.extension_health import recorded_failed_companions

    # A passive read can already see the later start even if its recovery never reached the file.
    recorded = recorded_failed_companions(drive_root, skill_name)
    if to_close := [n for n in names if n in recorded and n not in missing and n not in retained]:
        supervisor.close_recovered_failures(skill_name, to_close)
    if retained:
        return {"action": "retained_unresolved", "started": [], "missing": missing, "retained": retained}
    if not missing:
        return {"action": "already_running", "started": [], "missing": []}

    from ouroboros.config import get_skills_repo_path

    resolved_repo_path = get_skills_repo_path() if repo_path is None else repo_path
    skill = selected_skill or find_skill(
        drive_root, skill_name, repo_path=resolved_repo_path,
    )
    if skill is None:
        return {"action": "missing_skill", "started": [], "missing": missing}
    try:
        from ouroboros.skill_dependencies import auto_install_specs_for_skill

        auto_specs = auto_install_specs_for_skill(drive_root, skill)
    except Exception:
        log.debug("extension dependency spec probe failed for %s", skill.name, exc_info=True)
        auto_specs = []
    if auto_specs:
        deps_reason = _deps_block_reason(drive_root, skill)
        if deps_reason:
            return {
                "action": "deps_not_ready",
                "started": [],
                "missing": missing,
                "reason": deps_reason,
            }
    grant_status = grant_status_for_skill(drive_root, skill)
    if grant_status.get("blocked"):
        from ouroboros.skill_grant_follow import blocking_lists

        keys, permissions = blocking_lists(grant_status)  # excludes pending keys and held permissions only
        return {"action": "missing_grants", "started": [], "missing": missing, "missing_keys": keys,
                "missing_permissions": permissions}

    # Fix-round-6: resolved WITHOUT mkdir — the post-fence attach creates it.
    state_dir = skill_state_dir_path(drive_root, skill.name)
    # ABI-9 generation-bound recovery: publish under the lifecycle lock; the
    # seam re-validates that the publication observed above is still live —
    # an unload/reload completing since the snapshot is a typed refusal with
    # zero effects (no bundle resurrection, no filesystem writes).
    with _lifecycle_lock_for(skill_name):
        try:
            started = _publish_out_of_process_registration(
                skill,
                catalog={"companions": missing},
                drive_root=drive_root,
                state_dir=state_dir,
                settings_reader=settings_reader,
                granted_keys=list(grant_status.get("granted_keys") or []),
                dependency_site_dirs_enabled=bool(auto_specs),
                expected_generation=observed_generation, repo_path=resolved_repo_path,
            )
        except ExtensionStaleRecoveryError as exc:
            return {
                "action": "stale_recovery_refused",
                "started": [],
                "missing": missing,
                "reason": str(exc),
            }
        except Exception as exc:
            # An earlier companion in this attach may already have recorded recovery. If the failed attach
            # disposed its publication, report the load failure to passive readers as well as to this caller.
            with _lock:
                disposed = skill_name not in _extensions
            if disposed:
                try:
                    record_load_failure(skill_name, skill,
                                        f"skill {skill_name!r} companion recovery failure: {failure_words(skill_name, exc)}")
                    after = runtime_state_for_skill_name(skill_name, drive_root, repo_path=resolved_repo_path)
                    after.update(action="extension_load_error", companions={"action": "recovery_failed"})
                    _finalize_extension_reconcile(after, drive_root, skill, reason="companion_recovery_failed")
                    if return_disposed_state:
                        return after
                except Exception:
                    log.warning("Could not record companion recovery failure for %s", skill_name,
                                exc_info=discloses_failure(skill_name))
            raise
    return {"action": "started_missing" if started == missing else "start_deferred", "started": started, "missing": missing}


def load_extension(
    skill: LoadedSkill,
    settings_reader: Callable[[], Dict[str, Any]],
    *,
    drive_root: Optional[pathlib.Path] = None,
    skills: Optional[List[LoadedSkill]] = None,
    repo_path: str | None = None,
    _force_in_process: bool = False,
) -> Optional[str]:
    """Load a fresh-reviewed enabled extension, returning a UI-safe error.

    ``drive_root`` must be explicit; defaulting to owner data would pollute
    tests and alternate-drive runtimes.
    """
    if drive_root is None:
        raise TypeError("load_extension requires explicit drive_root")
    from ouroboros.skill_install_record import activation_blocks_setup

    # The runner already holds the call's lease, or the waiting catalog parent's borrow.
    child = _force_in_process and os.environ.get("OUROBOROS_EXTENSION_PROCESS_CHILD") == "1"
    lease = nullcontext("") if child else skill_use_lease(drive_root, skill.name, reuse_owned_replacement=True)
    with _lifecycle_lock_for(skill.name), lease as refusal:
        if not child and (refusal or activation_blocks_setup(drive_root, skill.name)):
            remember_activation_deferral(drive_root, skill.name)
            return refusal or "activation_unsettled"
        return realtime_load_refusal(skill.name) or _load_extension_locked(
            skill, settings_reader, drive_root=drive_root, skills=skills, repo_path=repo_path,
            _force_in_process=_force_in_process)


def _load_extension_locked(skill, settings_reader, *, drive_root, skills, repo_path, _force_in_process):
    if not skill.manifest.is_extension():
        return f"skill {skill.name!r} is not type=extension"
    if skill.load_error:
        return f"skill {skill.name!r} has load_error: {skill.load_error}"
    if not skill.enabled:
        return f"skill {skill.name!r} is disabled"
    try:
        current_hash = compute_content_hash(
            skill.skill_dir,
            manifest_entry=skill.manifest.entry,
            manifest_scripts=skill.manifest.scripts,
        )
    except SkillPayloadUnreadable as exc:
        return (
            f"skill {skill.name!r} payload unreadable at load time: "
            f"{exc}. Fix filesystem state and re-enable."
        )
    runtime_state = _extension_runtime_state(
        skill,
        current_hash=current_hash,
        drive_root=pathlib.Path(drive_root),
        skills=skills,
        repo_path=repo_path,
    )
    if runtime_state["reason"] == "deployment_untrusted":  # nothing of it is imported, cataloged or launched
        return f"skill {skill.name!r} does not run on this service: {runtime_state['load_error']}"
    if runtime_state["reason"] == "skill_conflict":
        conflict_names = list((runtime_state.get("conflict") or {}).get("skills") or [])
        return (
            f"skill {skill.name!r} conflicts with enabled skills "
            f"{conflict_names}. Disable the conflicting skill first."
        )
    # Light mode permits reviewed extensions; stale review and other gates remain.
    gate = runtime_state.get("review_gate") or skill.review.gate_for(current_hash)
    if not gate.get("executable_review", False):
        return (
            f"skill {skill.name!r} has no current executable review authority "
            f"(status={skill.review.status!r}, "
            f"stale={skill.review.is_stale_for(current_hash)}, "
            f"reason={gate.get('blocking_reason')})"
        )
    # ABI-1: negotiate the manifest against this host's PluginAPI BEFORE any
    # plugin import or out-of-process catalog. Absent field -> the LEGACY
    # generation (grandfathered on its existing hash-bound PASS); a declared
    # field is held to the full contract with typed, educational refusals.
    from ouroboros.contracts.plugin_api import negotiate_plugin_api

    negotiation = negotiate_plugin_api(skill.manifest, mode=current_execution_mode())
    if not negotiation.ok:
        return f"skill {skill.name!r} PluginAPI negotiation refused: {negotiation.error}"
    entry_path = _plugin_entry_path(skill)
    if entry_path is None:
        return (
            f"skill {skill.name!r} manifest.entry does not resolve to a "
            "file inside the skill directory"
        )

    drive_root = pathlib.Path(drive_root)
    state_dir = skill_state_dir(drive_root, skill.name)
    child_in_process_load = _force_in_process and os.environ.get("OUROBOROS_EXTENSION_PROCESS_CHILD") == "1"
    if not child_in_process_load:
        _sweep_stale_extension_imports(drive_root, skill.name, current=skill)
    try:
        from ouroboros.skill_dependencies import auto_install_specs_for_skill

        auto_specs = auto_install_specs_for_skill(pathlib.Path(drive_root), skill)
    except Exception:
        log.debug("extension dependency spec probe failed for %s", skill.name, exc_info=True)
        auto_specs = []
    if auto_specs:
        deps_reason = _deps_block_reason(pathlib.Path(drive_root), skill)
        if deps_reason:
            from ouroboros.skill_dependencies import dependency_sentence

            return dependency_sentence(deps_reason)  # the same sentence liveness shows for this code

    # Core settings and privileged host capabilities require owner grants (``skill_grant_follow``).
    grant_status = grant_status_for_skill(pathlib.Path(drive_root), skill)
    if grant_status.get("blocked"):
        from ouroboros.skill_grant_follow import blocking_items

        return (f"skill {skill.name!r} is missing owner grants for {blocking_items(grant_status)}. "
                "Grant access on its card in Extensions → Skills.")
    granted_core = list(grant_status.get("granted_keys") or [])
    if not _force_in_process:
        try:
            from ouroboros.extension_process_runner import (
                catalog_extension_surfaces,
                extension_requires_process_isolation,
            )

            if extension_requires_process_isolation(skill.skill_dir, bool(auto_specs)):
                runtime_identity = extension_import_identity(skill)
                catalog = catalog_extension_surfaces(
                    skill,
                    drive_root=pathlib.Path(drive_root),
                    repo_dir=pathlib.Path(__file__).resolve().parents[1],
                    skills_repo_path=skill.skill_dir.parent,
                    settings_reader=settings_reader,
                )
                # ABI-9: surfaces AND companions publish as ONE staged
                # snapshot; the seam routes any failure to dispose+unload.
                _publish_out_of_process_registration(
                    skill,
                    catalog=catalog,
                    drive_root=pathlib.Path(drive_root),
                    state_dir=state_dir,
                    settings_reader=settings_reader,
                    granted_keys=granted_core,
                    dependency_site_dirs_enabled=bool(auto_specs),
                    current_hash=current_hash,
                    plugin_api_generation=negotiation.generation, repo_path=repo_path,
                    runtime_identity=runtime_identity,
                )
                with _lock:
                    bundle = _extensions[skill.name]
                    bundle.catalog_identity = catalog.get("_cache_identity")
                return None
        except Exception as exc:
            unload_extension(skill.name)
            log.error("extension %s failed to catalog out-of-process", skill.name, exc_info=discloses_failure(skill.name))
            return f"skill {skill.name!r} out-of-process catalog failure: {failure_words(skill.name, exc)}"
    staged_import_root: Optional[pathlib.Path] = None
    module_key = _module_key(skill.name)
    api: Optional[PluginAPIImpl] = None
    try:
        invalidate_import_caches()
        staged_import_root, entry_path = _stage_extension_import_tree(
            skill,
            state_dir=state_dir,
            entry_path=entry_path,
        )
        # Package-style spec preserves relative imports from the staged entry dir.
        spec = importlib.util.spec_from_file_location(
            module_key,
            entry_path,
            submodule_search_locations=[str(entry_path.parent)],
        )
        if spec is None or spec.loader is None:
            return f"skill {skill.name!r}: importlib could not build spec"
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_key] = module
        with isolated_site_dirs_scope(skill.skill_dir, enabled=bool(auto_specs)):
            spec.loader.exec_module(module)
            register = getattr(module, "register", None)
            if not callable(register):
                # Sibling imports may already be in sys.modules; purge the package.
                unload_extension(skill.name)
                return (
                    f"skill {skill.name!r} plugin.py does not export a "
                    "register(api) callable"
                )
            api = PluginAPIImpl(_PluginAPIConfig(
                skill_name=skill.name,
                permissions=list(skill.manifest.permissions or []),
                env_allowlist=list(skill.manifest.env_from_settings or []),
                state_dir=state_dir,
                settings_reader=settings_reader,
                drive_root=pathlib.Path(drive_root),
                granted_keys=granted_core,
                subscribe_events=list(getattr(skill.manifest, "subscribe_events", []) or []),
                companion_processes=list(getattr(skill.manifest, "companion_processes", []) or []),
                skill_dir=skill.skill_dir,
                runtime_skill_dir=(staged_import_root / "skill") if staged_import_root is not None else None,
                dependency_site_dirs_enabled=bool(auto_specs),
                plugin_api_generation=negotiation.generation,
                loaded_skill=skill,
            ))
            if current_execution_mode() is ExecutionMode.IN_PROCESS:
                api._disclose_model_capable_dispatch("register", "register")
            register(api)
            stage_contributions(api, skill, current_hash)
            # ABI-9: nothing register() staged is visible yet; publish the
            # whole snapshot atomically (validate -> swap -> attach; deferred
            # side effects attach only after the swap).
            api._publish_registrations(
                content_hash=current_hash,
                skill_dir=str(skill.skill_dir.resolve()),
                import_root=str(staged_import_root) if staged_import_root is not None else None, repo_path=repo_path,
            )
            with _lock:
                _extension_modules[skill.name] = module
                bundle = _extensions.get(skill.name)
                for kind, live, _label in SURFACE_KINDS:
                    for tool_name in getattr(bundle, kind, ()) if kind in {"tools", "search_adapters"} else ():
                        live[tool_name]["skills_repo_path"] = str(skill.skill_dir.parent)
    except ExtensionRegistrationError as exc:
        # A refused validation published nothing (abort discards the staged
        # snapshot); a post-swap attach failure DID publish — either way
        # unload_extension is the standard dispose path and reaps whatever
        # the bundle recorded, then the imported package is purged.
        if api is not None:
            api._abort_registration()
        unload_extension(skill.name)
        return f"skill {skill.name!r} registration error: {failure_words(skill.name, exc, typed=False)}"
    except Exception as exc:
        if api is not None:
            api._abort_registration()
        unload_extension(skill.name)
        log.error("extension %s failed to load", skill.name, exc_info=discloses_failure(skill.name))
        return f"skill {skill.name!r} load failure: {failure_words(skill.name, exc)}"
    finally:
        if skill.name not in _extensions:
            if staged_import_root is not None:
                release_extension_import_tree(staged_import_root)
    return None


def unload_extension(skill_name: str, *, expected_generation: str | None = None) -> bool:
    """Unload one extension; a non-None ``expected_generation`` binds disposal
    (ABI-9 recovery failure path) to ONLY the publication whose generation the
    caller observed or made: a missing bundle or a different (newer)
    generation is disclosed and left untouched. Returns whether it ran."""
    with _lifecycle_lock_for(skill_name):
        if expected_generation is not None:
            with _lock:
                bundle = _extensions.get(skill_name)
                live_generation = str(bundle.generation_digest or "") if bundle is not None else ""
            if bundle is None or live_generation != str(expected_generation):
                log.warning(
                    "extension %s generation-bound disposal skipped: expected generation %r, live %r",
                    skill_name, str(expected_generation), live_generation or None,
                )
                return False
        _unload_extension_locked(skill_name)
        return True


def _unload_extension_locked(skill_name: str) -> None:
    """Remove one extension's surfaces and purge its package from sys.modules.

    ABI-9 unload visibility (fix-round-3): the extension loses its INPUTS
    first — the event-bus unsubscribe and the runtime-API close happen BEFORE
    the bundle and its surfaces leave the registries, so a publish STARTED
    after the unsubscribe can never deliver into an extension whose surfaces
    are already gone. Residual by design (EventBus copy semantics, see
    ``EventBus.publish``): a publisher that copied the handler under the bus
    lock BEFORE the unsubscribe may still invoke it afterwards; the
    ``_unloading`` latch — set in the same registry-lock hold that snapshots
    the subscription ids, so no new publication can interleave — and the
    closed runtime API make such a late call a no-op against the host.
    """
    with _lock:
        bundle = _extensions.get(skill_name)
        event_subscriptions = list(bundle.event_subscriptions) if bundle else []
        api_instances = list(bundle.api_instances) if bundle else []
        if bundle:
            _unloading.add(skill_name)
    try:
        # 1) Close visibility: after this, a NEW publish finds no subscription
        #    and every runtime API call answers as closed.
        bus = get_global_event_bus()
        for sub_id in event_subscriptions:
            bus.unsubscribe(sub_id)
        for api in api_instances:
            close = getattr(api, "_close_runtime_access", None)
            if callable(close):
                close()
        # 2) Only now remove the bundle and its published surfaces.
        with _lock:
            bundle = _extensions.pop(skill_name, None)
            _extension_modules.pop(skill_name, None)
            import_root = pathlib.Path(bundle.import_root) if bundle and bundle.import_root else None
            callbacks = list(bundle.unload_callbacks) if bundle else []
            companion_names = list(bundle.companion_names) if bundle else []
            supervised_futures = list(bundle.supervised_futures) if bundle else []
            if bundle:
                for kind, live, _label in SURFACE_KINDS:
                    for key in getattr(bundle, kind):
                        live.pop(key, None)
        for future in supervised_futures:
            try:
                future.cancel()
            except Exception:
                log.debug("Failed to cancel supervised task for %s", skill_name, exc_info=True)
        supervisor = get_global_supervisor()
        if supervisor is not None:
            for raw_name in companion_names:
                name = str(raw_name or "")
                if name and not name.startswith(("task:", "worker-skip:")):
                    supervisor.stop(skill_name, name)
        for callback in callbacks:
            _run_unload_callback(skill_name, callback)
        prefix = _module_key(skill_name)
        for mod_name in list(sys.modules):
            if mod_name == prefix or mod_name.startswith(prefix + "."):
                sys.modules.pop(mod_name, None)
        if import_root is not None:
            release_extension_import_tree(import_root)
    finally:
        with _lock:
            _unloading.discard(skill_name)


def reload_all(
    drive_root: pathlib.Path,
    settings_reader: Callable[[], Dict[str, Any]],
    *,
    repo_path: str | None = None,
) -> Dict[str, Any]:
    """Refresh all extension liveness and return ``skill: error_or_None``; the measured window counts the
    ``skills`` it discovered (hashes and catalog runs are counted where they happen)."""
    from ouroboros.contracts.skill_payload_policy import skill_activation_journal_dir
    from ouroboros.context_timing import counted
    from ouroboros.extension_health import fresh_code_stamp, record_health_for_runtime_state
    from ouroboros.skill_install_record import activation_blocks_setup, read_skill_activation_projection

    def capture(revision: tuple[int, ...]):
        pending = {p.stem for p in skill_activation_journal_dir(drive_root).glob("*.json")
                   if activation_blocks_setup(drive_root, p.stem)}
        return revision, pending, discover_skills(drive_root, repo_path=repo_path)

    # A rollback can replace both the target and its conflict declarations inside a single discovery.
    revision, pending, skills = read_skill_activation_projection(drive_root, capture)
    counted("skills", len(skills))
    skills = [s for s in skills if s.name not in pending]
    targets: dict[str, LoadedSkill | None] = dict.fromkeys(pending)
    targets.update((s.name, s) for s in skills if s.manifest.is_extension())
    health_stamp = fresh_code_stamp()
    results: Dict[str, Any] = {}
    with _lock:
        loaded_names = set(_extensions.keys())
    # Also reclaim removed payloads after a process restart (empty registry).
    state_skills = pathlib.Path(drive_root) / "state" / "skills"
    cached_names = {p.name for p in state_skills.iterdir() if (p / "__extension_imports").is_dir()} if state_skills.is_dir() else set()
    for gone in (loaded_names | cached_names) - targets.keys():
        try:
            if activation_blocks_setup(drive_root, gone):
                targets[gone] = None
            elif refusal := realtime_load_refusal(gone):
                results[gone] = refusal
            else:
                unload_extension(gone)
                _sweep_stale_extension_imports(drive_root, gone)
        except Exception as exc:
            log.error("Extension reload cleanup failed for %s; continuing", gone, exc_info=discloses_failure(gone))
            results[gone] = failure_words(gone, exc)
    for name, skill in targets.items():
        try:
            state = reconcile_extension(
                name,
                drive_root,
                settings_reader,
                repo_path=repo_path,
                skills=skills if skill is not None else None,
                _activation_revision=revision,
                retry_load_error=True,
                health_stamp=health_stamp,
            )
            load_error = state.get("load_error")
            if load_error:
                log.error("Extension reload failed for %s: %s", name, load_error)
            results[name] = load_error or (None if state.get("desired_live") else state.get("reason"))
        except Exception as exc:
            log.error("Extension reload failed for %s; continuing", name, exc_info=discloses_failure(name))
            results[name] = error = failure_words(name, exc)
            if skill is None:
                continue
            record_load_failure(name, skill, error)
            try:
                failure_state = {"desired_live": True, "reason": "load_error", "load_error": error,
                                 "process": "server" if is_server_process() else "worker"}
                record_health_for_runtime_state(
                    drive_root, skill.name, failure_state, stamp=health_stamp,
                    foreign=_publication_facts(skill.name, skill, settled=True)[2],
                    observe_retained=lambda s=failure_state, k=skill: _observe_retained_companions(s, k),
                )
            except Exception:
                log.debug("extension health record failed for %s", skill.name, exc_info=True)
    # Whole-set announcement: the per-skill reconciles above miss the pool the
    # "gone" sweep unloaded and an install with no extension skills left at all.
    _announce_extension_state_change(drive_root, "", reason="reload_all")
    return results


def get_tool(name: str) -> Optional[Dict[str, Any]]:
    """The registered tool, if any (ABI-9: legacy descriptors digest-stamped)."""
    return _registry_get_tool_stamped(name)


__all__ = [
    "PluginAPIImpl", "is_extension_live", "load_extension", "reconcile_extension",
    "ensure_companions_running", "unload_extension", "reload_all", "runtime_state_for_skill_name", "snapshot",
    "live_widget_projection", "live_module_sources",
    "get_tool", "list_ws_handlers", "list_routes", "list_companion_names",
    "current_execution_mode",
]
