"""Owner decisions about safety: two levels, rules and the resolved checkers."""

from typing import Any

from starlette.requests import Request
from starlette.responses import JSONResponse

from ouroboros.deployment_policy import choice_refusal
from ouroboros.gateway._helpers import request_json_or
from ouroboros.gateway.owner_settings import (
    MANAGED_BY_DEPLOYMENT, _owner_audit, _owner_update_settings, owner_write_guard, record_settings_change,
    settings_document_mutation, unsaved_error, BindingRefused, CommitBoundary, settings_receipt, post_commit_failure_response, settings_roster_error,
)

from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_WINDOWS_KEY, MODEL_PROCESSING_PREFERENCES_KEY, MODEL_ROLE_SETTINGS
from ouroboros.remote_placement import COMPUTERS_KEY, normalize_subagent_computers

# Models inherits Light then Main. The same owner transaction can edit that
# inherited route or the catalog mark without exposing a generic-save bypass.
SAFETY_MODEL_KEYS = frozenset({
    "OUROBOROS_MODEL_SAFETY", "OUROBOROS_MODEL_SAFETY_RECHECK",
    "OUROBOROS_MODEL_SAFETY_RECHECK_ACCOUNT", "OUROBOROS_MODEL_SAFETY_RECHECK_PROCESSING",
    "OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL",
    "USE_LOCAL_LIGHT", "USE_LOCAL_MAIN", "OUROBOROS_MODEL_ACCOUNTS",
    "OUROBOROS_MODEL_CONTEXT_WINDOWS", "OUROBOROS_MODEL_PROCESSING_PREFERENCES",
    "OUROBOROS_SUBAGENTS",
})
_ROLE_MAPS = {MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_WINDOWS_KEY, MODEL_PROCESSING_PREFERENCES_KEY}
_ROLE_COMPANIONS = ({MODEL_ROLE_SETTINGS["vision"]}, {MODEL_ROLE_SETTINGS["consciousness"], "USE_LOCAL_CONSCIOUSNESS"})


def audit_safety_change(request: Request, before: dict, after: dict) -> None:
    """Record resolved checker changes, including unauthored provider proposals."""
    from ouroboros.config import safety_configuration, get_runtime_mode

    previous, current = safety_configuration(before), safety_configuration(after)
    if previous != current:
        keys = (SAFETY_MODEL_KEYS | {COMPUTERS_KEY, "OUROBOROS_SAFETY_MODE",
                                     "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE", "OUROBOROS_SAFETY_OWNER_RULES"})
        _owner_audit(request, "safety_settings", {"runtime_mode": get_runtime_mode(),
                    "changed_settings": sorted(k for k in keys if before.get(k) != after.get(k)),
                    "previous_checker": previous[0], "checker": current[0]})


async def _write(request: Request, writer: Any) -> JSONResponse:
    from ouroboros.gateway.settings import _run_settings_writer

    return await _run_settings_writer(writer, request, await request_json_or(request, {}))


@owner_write_guard
async def api_owner_safety_mode(request: Request) -> JSONResponse:
    return await _write(request, _api_owner_safety_mode_sync)


def _api_owner_safety_mode_sync(request: Request, body: Any) -> JSONResponse:
    from ouroboros import config

    if not isinstance(body, dict):
        return unsaved_error("Expected a JSON object", 400)
    kind = body.get("kind", "your_work")
    if kind not in {"your_work", "consciousness"}:
        return unsaved_error("'kind' must be your_work or consciousness", 400)
    mode = str(body.get("mode") or "").strip().lower()
    if mode not in config.VALID_SAFETY_MODES:
        return unsaved_error("'mode' must be one of: full, light, off", 400)
    key = "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE" if kind == "consciousness" else "OUROBOROS_SAFETY_MODE"
    if refusal := choice_refusal(key, mode):  # even when the document already says so
        return unsaved_error(refusal, 403, code=MANAGED_BY_DEPLOYMENT)
    return _persist(request, {key: mode}, "safety_mode", {"kind": kind, "safety_mode": mode},
                    response={"safety_mode": mode})


@owner_write_guard
async def api_owner_safety_rules(request: Request) -> JSONResponse:
    return await _write(request, _api_owner_safety_rules_sync)


def _api_owner_safety_rules_sync(request: Request, body: Any) -> JSONResponse:
    rules = body.get("rules") if isinstance(body, dict) else None
    if not isinstance(rules, str) or len(rules.encode("utf-8")) > 64_000:
        return unsaved_error("'rules' must be text of at most 64,000 UTF-8 bytes", 400)
    return _persist(request, {"OUROBOROS_SAFETY_OWNER_RULES": rules}, "safety_rules",
                    {"rules_bytes": len(rules.encode("utf-8"))}, response={"rules": rules})


@owner_write_guard
async def api_owner_safety_model(request: Request) -> JSONResponse:
    return await _write(request, _api_owner_safety_model_sync)


def _api_owner_safety_model_sync(request: Request, body: Any) -> JSONResponse:
    settings = body.get("settings") if isinstance(body, dict) else None
    if not isinstance(settings, dict) or not settings:
        return unsaved_error("'settings' must contain Safety Supervisor model or catalog settings only", 400)
    keys = settings.keys()
    role = ""
    if "role_options" in body:
        from ouroboros.gateway.owner_authorship import role_map_request

        try:
            role = role_map_request(body["role_options"], settings, body.get("if_unchanged"), fallback=False)
        except ValueError as exc:
            if isinstance(exc, BindingRefused):
                raise
            return unsaved_error(str(exc), 400)
    if keys - (SAFETY_MODEL_KEYS | {COMPUTERS_KEY}):
        # Vision and Consciousness keep the normal Settings door for their route alone. A route and its maps
        # cannot be written separately: admit just this editor's fields to the existing owner transaction.
        if not keys & _ROLE_MAPS or not any(keys <= route | _ROLE_MAPS for route in _ROLE_COMPANIONS):
            return unsaved_error("'settings' must contain Safety Supervisor model or catalog settings only", 400)
        conditions = body.get("if_unchanged")
        if not isinstance(conditions, dict) or any(not conditions.get(key) for key in keys):
            return unsaved_error("Reload Settings before saving the role and its options.", 409, code="settings_changed_elsewhere")
    project_tier = body.get("project_retained_main_tier", False)
    if type(project_tier) is not bool:
        return unsaved_error("'project_retained_main_tier' must be a boolean", 400)
    if project_tier:
        if role:
            return unsaved_error("Choose either scoped role options or a retained Main tier projection.", 400)
        from ouroboros.gateway.owner_effort import MAIN_BINDING_KEYS

        tier = settings.get(MODEL_PROCESSING_PREFERENCES_KEY)
        if not (isinstance(tier, dict) and tier.keys() == {"main"} and isinstance(tier["main"], str)
                and settings.keys() & {"OUROBOROS_MODEL", "USE_LOCAL_MAIN"}):
            return unsaved_error("Send Main's route and its selected tier together, with only 'main' in the tier map.", 400)
        condition = body.get("if_unchanged")
        if not isinstance(condition, dict) or not all(condition.get(key) for key in MAIN_BINDING_KEYS):
            return unsaved_error("Reload Settings before saving Main's route and tier.", 409, code="settings_changed_elsewhere")
    if COMPUTERS_KEY in settings:
        if set(settings) != {"OUROBOROS_SUBAGENTS", COMPUTERS_KEY}:
            return unsaved_error("Save an agent's engine together with the Agents roster.", 400)
        condition = body.get("if_unchanged")
        if not isinstance(condition, dict) or any(not condition.get(key) for key in settings):
            return unsaved_error("Reload Settings before saving the agent and its engine.", 409, code="settings_changed_elsewhere")
        if error := normalize_subagent_computers(settings[COMPUTERS_KEY])[2]:
            return unsaved_error(error, 400, code="subagent_computers_invalid")
    if refusal := next(filter(None, (choice_refusal(key, value) for key, value in settings.items())), ""):
        return unsaved_error(refusal, 403, code=MANAGED_BY_DEPLOYMENT)  # role maps and the catalog: the write's own judge
    from ouroboros.configured_subagents import normalize_configured_subagents
    from ouroboros.config import safety_configuration
    from ouroboros.gateway.settings import ALLOW_EMPTY_REVIEW_POOL
    from ouroboros.model_slots import normalize_processing_preference
    from ouroboros.safety_config import SAFETY_RECHECK_KEYS, SAFETY_RECHECK_PROCESSING_KEY

    settings = dict(settings)
    try:
        for key, value in settings.items():
            if (key in MODEL_ROLE_SETTINGS.values() or key in SAFETY_RECHECK_KEYS) and not isinstance(value, str):
                raise ValueError(f"{key} must be a string")
            if key == SAFETY_RECHECK_PROCESSING_KEY and value.strip():
                settings[key] = normalize_processing_preference(value)
            if key.startswith("USE_LOCAL_") and not isinstance(value, bool):
                raise ValueError(f"{key} must be a boolean")
        if "OUROBOROS_SUBAGENTS" in settings:
            canonical = normalize_configured_subagents(settings["OUROBOROS_SUBAGENTS"])[1]
            settings["OUROBOROS_SUBAGENTS"] = canonical
        if not role:
            safety_configuration(settings)
        # What Main or a role that follows it would newly send to a server engine: judged under the write with the
        # owner's ``recipient_confirmation`` beside ``settings`` (gateway.settings._run_settings_writer); this door may
        # move the checker, so its answer may send Safety's checks there (remote_recipients).
        return _persist(request, settings, "safety_model", {"changed_settings": sorted(settings)},
                        if_unchanged=body.get("if_unchanged"), allow_empty=body.get(ALLOW_EMPTY_REVIEW_POOL) is True,
                        project_retained_main_tier=project_tier, role_options=role)
    except BindingRefused:
        raise  # The shared owner guard preserves the Main binding's typed refusal.
    except (TypeError, ValueError) as exc:
        return unsaved_error(str(exc), 400)


def _persist(request: Request, changes: dict, action: str, audit: dict, *, response: dict | None = None,
             if_unchanged: dict | None = None, allow_empty: bool = False,
             project_retained_main_tier: bool = False, role_options: str = "") -> JSONResponse:
    """One Safety owner write; its committed old → new is the shared settings record, and the
    endpoint's own action keeps only what was asked."""
    from ouroboros.config import apply_settings_to_env
    from ouroboros.gateway.owner_authorship import check_role_map_sources, role_maps_in_force

    def merge(current):
        fields = role_maps_in_force(current, changes, role_options) if role_options else changes
        proposed = {**current, **fields}
        if role_options:
            check_role_map_sources(role_options, current, proposed, if_unchanged or {})
        if action == "safety_model":
            from ouroboros.config import load_settings_lock_held
            from ouroboros.configured_subagents import normalize_configured_subagents, parse_configured_subagents
            from ouroboros.gateway.settings import REVIEW_LANES_KEY, review_pool_save_judgement
            from ouroboros.remote_placement import save_route_error
            from ouroboros.safety_config import SAFETY_RECHECK_MODEL_KEY
            from ouroboros.server_runtime import has_startup_ready_provider

            # Saving the dedicated Second check (a model or explicit Off) retires any legacy Agents recheck mark
            # atomically from the merged roster (whether submitted alongside or kept from current) so Off never
            # falls back to a surviving rechecks_flags row and two authorities never coexist.
            if SAFETY_RECHECK_MODEL_KEY in fields and proposed.get("OUROBOROS_SUBAGENTS"):
                try:
                    raw_sub = proposed["OUROBOROS_SUBAGENTS"]
                    legacy = parse_configured_subagents(raw_sub)
                    if any(item.rechecks_flags for item in legacy.items):
                        import json as _json
                        doc = _json.loads(raw_sub) if isinstance(raw_sub, str) else dict(raw_sub)
                        doc["items"] = [{k: v for k, v in item.items() if k != "rechecks_flags"}
                                        for item in (doc.get("items") or ())]
                        proposed["OUROBOROS_SUBAGENTS"] = normalize_configured_subagents(doc)[1]
                except ValueError:
                    if "OUROBOROS_SUBAGENTS" in fields:
                        raise

            # Include operator-provided access, but leave compatibility writes to the admitted write's prologue.
            stored = load_settings_lock_held(persist_upgrades=False)
            if error := save_route_error(fields, stored):
                raise _RemoteRouteInvalid(error)
            effective = {**stored, **fields}
            if str(effective.get("LOCAL_MODEL_SOURCE", "") or "").strip() and not has_startup_ready_provider(effective):
                raise ValueError("Local-only setups must route at least one model to the local runtime.")
            if changes.get("OUROBOROS_SUBAGENTS") not in (None, ""):
                # A row editor must not turn an unreadable placement map into an empty one.
                if COMPUTERS_KEY in changes and (error := normalize_subagent_computers(stored.get(COMPUTERS_KEY))[2]):
                    raise ValueError(error)
                merged_sub = proposed["OUROBOROS_SUBAGENTS"]
                if error := settings_roster_error(merged_sub, stored, {**changes, "OUROBOROS_SUBAGENTS": merged_sub}):
                    raise ValueError(error)
                if error := review_pool_save_judgement(merged_sub, stored, allow_empty=allow_empty):
                    raise _EmptyReviewPool(error)
                proposed.pop(REVIEW_LANES_KEY, None)
        return proposed

    boundary = CommitBoundary()
    try:
        with settings_document_mutation():
            receipt = _owner_update_settings(merge, authored_keys=tuple(changes), allow_safety_lowering=True,
                                             if_unchanged=if_unchanged, boundary=boundary,
                                             project_retained_main_tier=project_retained_main_tier, role_options=role_options)
            record_settings_change(request, receipt)
            boundary.at("environment projection")
            from ouroboros.config import load_settings
            current = load_settings()
            apply_settings_to_env(current)
        _owner_audit(request, action, audit)
        answer = {"ok": True, **(response or {}), **settings_receipt(receipt)}
        if action == "safety_model":  # the roster is saved here too: its pool is warned of as by the generic save
            from ouroboros.subagent_runtime import review_pool_save_warning
            if warning := review_pool_save_warning(current):
                answer["warnings"] = [warning]
        return JSONResponse(answer)
    except Exception as exc:
        if boundary.committed:
            return post_commit_failure_response(exc, boundary)
        if isinstance(exc, _EmptyReviewPool):
            return unsaved_error(str(exc), 400, code="empty_review_pool")
        if isinstance(exc, _RemoteRouteInvalid):
            return unsaved_error(str(exc), 400, code="remote_route_role_invalid")
        raise


class _EmptyReviewPool(ValueError):
    """This exact locked roster needs the owner's empty-pool confirmation."""


class _RemoteRouteInvalid(ValueError):
    """A touched model role cannot use that computer in the settings being saved."""
