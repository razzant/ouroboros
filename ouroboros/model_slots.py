"""Tells which model, account, window and processing tier each role uses, and the order of fallbacks.

The Main/Heavy/Light/Vision/Consciousness/deep-review slots and the ordered
cross-model fallback chain, resolved from the environment with the shipped
defaults as the floor, plus the rename-alias migration that keeps a slot the
owner customized under its former key. Imported by ``provider_models`` as well
as by ``config``, which is why it holds no settings-file knowledge.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import logging
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from typing import AbstractSet, Mapping

from ouroboros.settings_defaults import SETTINGS_DEFAULTS
from ouroboros.settings_integrity import runtime_setting


log = logging.getLogger(__name__)
MODEL_ACCOUNTS_KEY = "OUROBOROS_MODEL_ACCOUNTS"
MODEL_CONTEXT_WINDOWS_KEY = "OUROBOROS_MODEL_CONTEXT_WINDOWS"
PROCESSING_PREFERENCE_KEY = "OUROBOROS_PROCESSING_PREFERENCE"
MODEL_PROCESSING_PREFERENCES_KEY = "OUROBOROS_MODEL_PROCESSING_PREFERENCES"
MODEL_ROLE_OPTION_KEYS = (MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_WINDOWS_KEY, MODEL_PROCESSING_PREFERENCES_KEY)
PROCESSING_PREFERENCES = ("standard", "fast", "economy")  # independently configured rows and legacy env fallback
# Main's role option and the tiers carried by rooms, work and calls also accept Ultrafast.
CALL_TIERS = (*PROCESSING_PREFERENCES, "ultrafast")
MODEL_ROLE_SETTINGS = {
    "main": "OUROBOROS_MODEL",
    "light": "OUROBOROS_MODEL_LIGHT",
    "safety": "OUROBOROS_MODEL_SAFETY",
    "vision": "OUROBOROS_MODEL_VISION",
    "consciousness": "OUROBOROS_MODEL_CONSCIOUSNESS",
    "deep_review": "OUROBOROS_MODEL_DEEP_SELF_REVIEW",
    "websearch": "OUROBOROS_WEBSEARCH_MODEL",
    "fallback": "OUROBOROS_MODEL_FALLBACKS",
}
# Empty single-model roles and the role whose route they follow when blank
# (``route_choice.model_role_slot_override``). ``main``, ``fallback``, ``websearch``,
# ``lead``, ``subagent:*`` and ``reviewer:*`` do not follow another role here.
ROLE_FOLLOWS: dict[str, str] = {
    "light": "main",
    "vision": "main",
    "consciousness": "main",
    "safety": "light",
}
_ENV_RETIRED_PROCESSING_WARNED = False


def normalize_processing_preference(value: object) -> str:
    """Validate the global default or an independently configured row's preference."""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("Processing preference must be a string")
    result = value.strip().lower()
    if result and result not in PROCESSING_PREFERENCES:
        raise ValueError("Processing preference must be standard, fast, economy, or empty to inherit")
    return result


def normalize_call_tier(value: object) -> str:
    """Validate Main's own tier or a tier carried by a room, work, helper snapshot or call."""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("A processing tier must be a string")
    result = value.strip().lower()
    if result and result not in CALL_TIERS:
        raise ValueError("A processing tier must be standard, fast, economy, ultrafast, or empty for Default")
    return result


def normalize_model_role_options(key: str, raw: object) -> tuple[dict, str]:
    """Validate role-owned options, never infer roles from model IDs.

    Empty account means Auto; zero/absent window means Auto, NOT a capacity.
    Empty processing means inherit; explicit standard is an ordinary service request.
    Fallback arrays retain order, matching the existing ordered model chain.
    Invalid pins must never silently degrade into automatic account selection.
    """
    if key not in MODEL_ROLE_OPTION_KEYS:
        raise ValueError(f"Unknown model role option: {key}")
    if raw is None or raw == "":
        raw = {}
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{key} must be a JSON object") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"{key} must be a JSON object")
    unknown_roles = [ascii(role) for role in raw if role not in MODEL_ROLE_SETTINGS]
    if unknown_roles:
        raise ValueError(
            f"{key}: unknown model role(s): {', '.join(unknown_roles)}. "
            f"Supported roles: {', '.join(MODEL_ROLE_SETTINGS)}. "
            "Check the role spelling or use a compatible application version; "
            "do not reset your settings. Packaged startup recovery: "
            "docs/DEPLOYMENT.md#unknown-model-role-at-startup"
        )
    def value(item: object) -> str | int:
        if key == MODEL_PROCESSING_PREFERENCES_KEY:
            return normalize_processing_preference(item)
        if key == MODEL_ACCOUNTS_KEY:
            if not isinstance(item, str):
                raise ValueError(f"{key}: an account must be a profile name or an empty Auto value")
            return item.strip()
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise ValueError(f"{key}: a context window must be a nonnegative integer")
        return item
    parsed = {}
    for role, option in raw.items():
        if role == "fallback":
            if not isinstance(option, list):
                raise ValueError(f"{key}: fallback must be an ordered array")
            parsed[role] = [value(item) for item in option]
        elif key == MODEL_PROCESSING_PREFERENCES_KEY and role == "main":
            parsed[role] = normalize_call_tier(option)
        else:
            parsed[role] = value(option)
    return parsed, json.dumps(parsed, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def processing_tiers(settings: dict) -> dict:
    """The composer's Main tier and retired-global placeholder (``default`` stays ``""`` for wire compatibility)."""
    try:
        main = model_role_option(MODEL_PROCESSING_PREFERENCES_KEY, "main", settings=settings)
    except ValueError:
        main = ""
    return {"main": main, "default": ""}


def model_role_option(key: str, role: str, *, settings: dict | None = None, model: str | None = None,
                      use_local: bool | None = None) -> str | int:
    """Read the declaration alone; no account's catalog evidence is used here."""
    return model_role_option_with_owner(key, role, settings=settings, model=model, use_local=use_local)[0]


def model_role_option_with_owner(key: str, role: str, *, settings: dict | None = None, model: str | None = None,
                                 use_local: bool | None = None) -> tuple[str | int, str]:
    """Read the option and its owning role. With a send route, refuse a pin on another subscription
    source or engine. API/local routes have no subscription pins; a window from another subscription reads Auto.
    Inherited tiers and windows apply only on the owning role's physical route."""
    from ouroboros.route_choice import live_route_scope

    with live_route_scope() if settings is None else nullcontext():
        value, owner = _authored_role_option_with_owner(key, role, settings=settings)
        if (model is not None and value and owner != role
                and key in (MODEL_PROCESSING_PREFERENCES_KEY, MODEL_CONTEXT_WINDOWS_KEY)):
            if str(model).strip() and not _same_physical_route(owner, str(model), use_local, settings):
                return ("" if key == MODEL_PROCESSING_PREFERENCES_KEY else 0), role
        if model is None or key == MODEL_PROCESSING_PREFERENCES_KEY or not value:
            return value, owner
        from ouroboros.provider_models import parse_model_route, subscription_binding_mismatch

        actual = parse_model_route(model, use_local=use_local)
        configured, local = _configured_option_route(owner, settings)
        declared = parse_model_route(configured, use_local=local)
        if key == MODEL_ACCOUNTS_KEY:
            if actual.kind != "claudexor":
                return "", role
            if reason := subscription_binding_mismatch(actual, declared):
                from ouroboros.llm_attempt import ConnectionUnavailable

                raise ConnectionUnavailable(model[:120], reason)
        elif "claudexor" in (actual.kind, declared.kind) and subscription_binding_mismatch(actual, declared):
            return 0, role
        return value, owner


def _configured_option_route(role: str, settings: dict | None) -> tuple[str, bool]:
    """A chain entry uses its own configured route; a single slot uses the route it follows."""
    from ouroboros.route_choice import box_checked, following_route

    def read(key: str) -> str:
        default = SETTINGS_DEFAULTS.get(key, "")
        return str((settings.get(key, default) if settings is not None else runtime_setting(key, default)) or "").strip()

    family, separator, position = role.partition(":")
    if family == "fallback" and separator:
        chain = _parse_model_list(read("OUROBOROS_MODEL_FALLBACKS")) if settings is not None else parse_fallback_chain()
        index = int(position) if position.isdigit() else -1
        model = chain[index] if 0 <= index < len(chain) else ""
        local = box_checked(read("USE_LOCAL_FALLBACK"), typed=settings is None)
        return model, local
    return following_route(family, read=lambda key: (
        settings.get(key) if settings is not None else runtime_setting(key, "")) or "")


def _role_breaks_follow(role: str, *, settings: dict | None = None) -> bool:
    """Whether ``role`` stops following ``ROLE_FOLLOWS[role]`` because it names an explicit model
    or switches to the local lane under a cloud Main (matching ``route_choice.model_role_slot_override``)."""
    from ouroboros.route_choice import box_checked

    setting = MODEL_ROLE_SETTINGS.get(role)
    if not setting:
        return True
    model = settings.get(setting, "") if settings is not None else runtime_setting(setting, "")
    if str(model or "").strip():
        return True
    box = f"USE_LOCAL_{role.upper()}"
    if box not in SETTINGS_DEFAULTS:
        return False
    typed = settings is None
    raw_box = settings.get(box, "") if settings is not None else runtime_setting(box, "")
    if not box_checked(raw_box, typed=typed):
        return False
    raw_main_local = settings.get("USE_LOCAL_MAIN", "") if settings is not None else runtime_setting("USE_LOCAL_MAIN", "")
    return not box_checked(raw_main_local, typed=typed)


def _follow_chain(role: str, *, settings: dict | None = None) -> tuple[str, ...]:
    """Ordered roles consulted for an empty single-model role, stopping at the first explicit model or local-lane break."""
    chain = [role]
    seen = {role}
    cur = role
    while cur in ROLE_FOLLOWS:
        if _role_breaks_follow(cur, settings=settings):
            break
        nxt = ROLE_FOLLOWS[cur]
        if nxt in seen:
            break
        seen.add(nxt)
        chain.append(nxt)
        cur = nxt
    return tuple(chain)


def _same_physical_route(owner_role: str, model: str, use_local: bool | None, settings: dict | None) -> bool:
    """Whether physical destination ``(model, use_local)`` matches ``owner_role``'s configured route."""
    from ouroboros.provider_models import parse_model_route

    cfg_model, cfg_local = _configured_option_route(owner_role, settings)
    if not cfg_model and not cfg_local:
        return True
    actual = parse_model_route(model, use_local=use_local)
    configured = parse_model_route(cfg_model, use_local=cfg_local)
    if actual.local or configured.local:
        return actual.local == configured.local
    return (actual.kind, actual.connection, actual.model) == (configured.kind, configured.connection, configured.model)


def _authored_role_option_with_owner(key: str, role: str, *, settings: dict | None = None) -> tuple[str | int, str]:
    """The role's authored or inherited option plus the owning role that supplied it."""
    default: str | int = 0 if key == MODEL_CONTEXT_WINDOWS_KEY else ""
    raw = (settings or {}).get(key, "") if settings is not None else runtime_setting(key, "")
    options, _canonical = normalize_model_role_options(key, raw)
    family, separator, position = role.partition(":")
    if family == "fallback" and separator:
        try:
            index = int(position)
        except ValueError:
            raise ValueError("Fallback model role requires its ordered index") from None
        rows = options.get("fallback", [])
        return (rows[index] if 0 <= index < len(rows) else default), role
    if role == "fallback":
        return default, role
    # Empty single-model roles follow ROLE_FOLLOWS for ordinary processing tier and manual context window;
    # subscription account pins stay role-owned (Auto) except Safety, which keeps its extended inheritance.
    if role in ROLE_FOLLOWS and (key != MODEL_ACCOUNTS_KEY or role == "safety"):
        for candidate in _follow_chain(role, settings=settings):
            val = options.get(candidate)
            if not val:
                continue
            if (key == MODEL_PROCESSING_PREFERENCES_KEY
                    and candidate != role and role != "safety" and val == "ultrafast"):
                continue
            return val, candidate
        return default, role
    return options.get(role, default), role


def _authored_role_option(key: str, role: str, *, settings: dict | None = None) -> str | int:
    """The role's authored option as saved (``model_role_option`` without a route)."""
    return _authored_role_option_with_owner(key, role, settings=settings)[0]


def _effective_slot_view(loaded: Mapping[str, object]) -> dict:
    """Pure read-only slot view with legacy aliases promoted and unauthored provider proposals overlaid."""
    from ouroboros.server_runtime import authored_model_slots, propose_unauthored_model_slots

    slot_view = migrate_legacy_slot_keys(dict(loaded))
    effective = {**SETTINGS_DEFAULTS, **slot_view}
    propose_unauthored_model_slots(effective, authored_model_slots(slot_view))
    return effective


def _fill_retired_processing(prefs: dict, legacy: str, slots: Mapping[str, object], chosen=()) -> bool:
    """Put ``legacy`` on Main and on single-model roles with an explicit/proposed model or local-lane break in
    ``slots``, each only where ``prefs`` leaves it blank; Fallbacks and Subagents keep caller/route defaults."""
    blank = [role for role in ("main", *ROLE_FOLLOWS, "websearch") if role not in chosen and not prefs.get(role)
             and (role == "main" or _role_breaks_follow(role, settings=slots))]
    prefs.update(dict.fromkeys(blank, legacy))
    return bool(blank)


def _whole_tier_map(document: Mapping[str, object]) -> bool:
    from ouroboros.settings_launch_inputs import has_role_map_layer

    key = MODEL_PROCESSING_PREFERENCES_KEY
    return key in document and not has_role_map_layer(document, key)


def retained_processing_pair(document: Mapping[str, object]) -> str:
    """The retired common tier remains for untouched roles until a whole map replaces it."""
    if _whole_tier_map(document):
        return ""
    try:
        return normalize_processing_preference(document.get(PROCESSING_PREFERENCE_KEY))
    except ValueError:
        return ""


def chat_takes_retired_processing(document: Mapping[str, object]) -> bool:
    """Whether a concrete Main Chat reads the document's retired tier as its own: a blank tier beside a saved role map
    (the first write drops that tier), an absent one beside none, so a Default saved there since stays Default."""
    if not str(document.get("OUROBOROS_MAIN_CHAT_MODEL") or "").strip():
        return False
    if _whole_tier_map(document):
        return not str(document.get("OUROBOROS_MAIN_CHAT_PROCESSING") or "").strip()
    return "OUROBOROS_MAIN_CHAT_PROCESSING" not in document


def migrate_retired_processing_preference(loaded: dict) -> bool:
    """Consume a valid or empty retired ``OUROBOROS_PROCESSING_PREFERENCE`` on read.

    A saved role map takes a non-empty legacy tier on its blank roles (``_fill_retired_processing``), and a concrete
    Main Chat takes it (``chat_takes_retired_processing``). Without a saved map the document keeps the pair as written,
    so the launch map applies first and the reader fills after it (``fill_retained_processing``): the old tier only
    where no per-role tier is set. An unreadable value stays in ``loaded`` so the retired-key purge
    drops and reports it with its successor.
    """
    if PROCESSING_PREFERENCE_KEY not in loaded:
        return False
    try:
        legacy = normalize_processing_preference(loaded.get(PROCESSING_PREFERENCE_KEY))
    except ValueError:
        return False
    if legacy and chat_takes_retired_processing(loaded):
        loaded["OUROBOROS_MAIN_CHAT_PROCESSING"] = legacy
    if legacy and not _whole_tier_map(loaded):
        return False
    loaded.pop(PROCESSING_PREFERENCE_KEY, None)
    try:
        prefs, _ = normalize_model_role_options(
            MODEL_PROCESSING_PREFERENCES_KEY, loaded.get(MODEL_PROCESSING_PREFERENCES_KEY),
        )
    except ValueError:
        return True
    if legacy and _fill_retired_processing(prefs, legacy, _effective_slot_view(loaded)):
        loaded[MODEL_PROCESSING_PREFERENCES_KEY] = normalize_model_role_options(
            MODEL_PROCESSING_PREFERENCES_KEY, prefs,
        )[1]
    return True


def fill_retained_processing(settings: dict, legacy: str, *, chosen=()) -> None:
    """A retained pair's tier on a read's final view, after the launch map: on blank Main and independent roles (the
    Main Chat, read from the document alone, took its own at the read seam)."""
    key = MODEL_PROCESSING_PREFERENCES_KEY
    prefs = normalize_model_role_options(key, settings.get(key))[0]
    if _fill_retired_processing(prefs, legacy, settings, chosen):
        settings[key] = normalize_model_role_options(key, prefs)[1]


def apply_retired_processing_for_env_slots(settings: dict, raw: object, env_authored: AbstractSet[str]) -> None:
    """Extend retired ``OUROBOROS_PROCESSING_PREFERENCE`` migration to role slots authored via environment variables."""
    if (not env_authored or not isinstance(raw, Mapping) or PROCESSING_PREFERENCE_KEY not in raw
            or MODEL_PROCESSING_PREFERENCES_KEY in env_authored):
        return
    slot_keys = (*MODEL_ROLE_SETTINGS.values(), "OUROBOROS_MAIN_CHAT_MODEL",
                 *(f"USE_LOCAL_{r.upper()}" for r in ("main", *ROLE_FOLLOWS, "websearch")))
    if not any(key in env_authored for key in slot_keys):
        return
    try:
        legacy = normalize_processing_preference(raw.get(PROCESSING_PREFERENCE_KEY))
        raw_prefs, _ = normalize_model_role_options(
            MODEL_PROCESSING_PREFERENCES_KEY, raw.get(MODEL_PROCESSING_PREFERENCES_KEY),
        )
        prefs, _ = normalize_model_role_options(
            MODEL_PROCESSING_PREFERENCES_KEY, settings.get(MODEL_PROCESSING_PREFERENCES_KEY),
        )
    except ValueError:
        return
    if not legacy:
        return
    changed = False
    for role in (*ROLE_FOLLOWS, "websearch"):
        if _role_breaks_follow(role, settings=settings) and not raw_prefs.get(role) and not prefs.get(role):
            prefs[role] = legacy
            changed = True
    if changed:
        settings[MODEL_PROCESSING_PREFERENCES_KEY] = normalize_model_role_options(
            MODEL_PROCESSING_PREFERENCES_KEY, prefs,
        )[1]
    if ("OUROBOROS_MAIN_CHAT_MODEL" in env_authored
            and str(settings.get("OUROBOROS_MAIN_CHAT_MODEL") or "").strip()
            and not str(settings.get("OUROBOROS_MAIN_CHAT_PROCESSING") or "").strip()):
        settings["OUROBOROS_MAIN_CHAT_PROCESSING"] = legacy


def carry_env_slot_processing_migration(prepared: dict, stored: object, effective: Mapping[str, object], *,
                                        map_chosen: bool = False, chat_tier_chosen: bool = False) -> None:
    """On the first save that purges ``OUROBOROS_PROCESSING_PREFERENCE`` beside a saved role map, keep tiers that
    env-authored role slots received at read time in ``prepared``'s role map without writing the env-owned model IDs
    onto disk, unless the write chose or unset that map (``map_chosen``). A retained pair (no saved map) is
    ``config.prepare_settings_for_persist``'s to keep or retire. An explicit chat tier (Default included) wins too."""
    if (not isinstance(stored, Mapping) or PROCESSING_PREFERENCE_KEY not in stored
            or not _whole_tier_map(stored)):
        return
    try:
        legacy = normalize_processing_preference(stored.get(PROCESSING_PREFERENCE_KEY))
        raw_prefs, _ = normalize_model_role_options(
            MODEL_PROCESSING_PREFERENCES_KEY, stored.get(MODEL_PROCESSING_PREFERENCES_KEY),
        )
        eff_prefs, _ = normalize_model_role_options(
            MODEL_PROCESSING_PREFERENCES_KEY, effective.get(MODEL_PROCESSING_PREFERENCES_KEY),
        )
        prep_prefs, _ = normalize_model_role_options(
            MODEL_PROCESSING_PREFERENCES_KEY, prepared.get(MODEL_PROCESSING_PREFERENCES_KEY),
        )
    except ValueError:
        return
    if not legacy:
        return
    changed = False
    for role in () if map_chosen else (*ROLE_FOLLOWS, "websearch"):
        if eff_prefs.get(role) == legacy and not raw_prefs.get(role) and not prep_prefs.get(role):
            prep_prefs[role] = legacy
            changed = True
    if changed:
        prepared[MODEL_PROCESSING_PREFERENCES_KEY] = normalize_model_role_options(
            MODEL_PROCESSING_PREFERENCES_KEY, prep_prefs,
        )[1]
    if (not chat_tier_chosen and effective.get("OUROBOROS_MAIN_CHAT_PROCESSING") == legacy
            and not str(stored.get("OUROBOROS_MAIN_CHAT_PROCESSING") or "").strip()
            and not str(prepared.get("OUROBOROS_MAIN_CHAT_PROCESSING") or "").strip()):
        prepared["OUROBOROS_MAIN_CHAT_PROCESSING"] = legacy


def _legacy_env_processing_preference() -> str:
    """Stateless Docker/headless fallback for the retired ``OUROBOROS_PROCESSING_PREFERENCE`` env var."""
    global _ENV_RETIRED_PROCESSING_WARNED
    raw = runtime_setting(PROCESSING_PREFERENCE_KEY, "")
    if not str(raw or "").strip():
        return ""
    try:
        value = normalize_processing_preference(raw)
    except ValueError:
        return ""
    if value and not _ENV_RETIRED_PROCESSING_WARNED:
        _ENV_RETIRED_PROCESSING_WARNED = True
        log.warning(
            "OUROBOROS_PROCESSING_PREFERENCE is retired; using its environment value %r as a fallback "
            "below role inheritance. Configure per-role tiers in OUROBOROS_MODEL_PROCESSING_PREFERENCES.",
            value,
        )
    return value


def resolve_processing_preference(role: str = "", *, override: str | None = None,
                                 settings: dict | None = None, strict_retired: bool = True,
                                 allow_env_fallback: bool | None = None,
                                 model: str | None = None, use_local: bool | None = None) -> str:
    """Resolve a captured call once: explicit call, authored/inherited role, then retired-env fallback.

    A call's explicit empty value preserves its captured legacy behavior. Authored
    empty role/actor values instead inherit before that call is captured. Native
    exact overrides are applied at the transport boundary, outside this preference.
    """
    if override is not None:
        return normalize_call_tier(override)
    role_value = model_role_option(MODEL_PROCESSING_PREFERENCES_KEY, role, settings=settings,
                                   model=model, use_local=use_local)
    if role_value:
        return str(role_value)  # already validated for its role, including a role that follows Main
    if settings is not None:
        raw = settings.get(PROCESSING_PREFERENCE_KEY, "")
        try:
            found = normalize_processing_preference(raw)
        except ValueError:
            if strict_retired:
                raise
            found = ""
        if found:
            return found
        if allow_env_fallback is not True:
            return ""
    elif allow_env_fallback is False:
        return ""
    return _legacy_env_processing_preference()


def acting_model_role(ctx: object, *, model_role: str = "") -> str:
    """The explicit call, cold-restored actor, then live fit; never a pending tool choice."""
    return str(model_role or getattr(ctx, "_restored_context_model_role", "")
               or getattr(getattr(ctx, "context_fit_plan", None), "model_role", "") or "")


def _acting_task_role(task: dict, context_fit_plan: object = None) -> tuple[str, str, dict | None, dict]:
    from ouroboros.route_choice import LEAD_KEY, LEAD_ROLE, lead_snapshot
    from ouroboros.supervisor_route import supervisor_binding

    cognitive, supervisor_role = supervisor_binding(task)
    metadata = task.get("task_metadata", task.get("metadata", {}))
    metadata = metadata if isinstance(metadata, dict) else {}
    actor = task.get("configured_subagent", metadata.get("configured_subagent", {}))
    actor = actor if isinstance(actor, dict) else {}
    route = actor.get("route") or {}
    actor_id = str(actor.get("selected_subagent_id") or "")
    actor_role = supervisor_role or (f"subagent:{actor_id}" if actor_id and route.get("kind") == "api_model" else "main")
    delegated = str(task.get("delegation_role") or metadata.get("delegation_role") or "").lower() == "subagent"
    lead_snap = lead_snapshot(metadata.get(LEAD_KEY)) if actor_role == "main" and not delegated else None
    lead_role = ("main" if lead_snap["source"] == "main" else LEAD_ROLE) if lead_snap else ""
    actor_role = lead_role or actor_role
    metadata_role = metadata.get("model_role") if metadata.get("model_role") != LEAD_ROLE else ""
    role = str(task.get("model_role") or getattr(context_fit_plan, "model_role", "")
               or lead_role or metadata_role or actor_role)
    return role, actor_role, cognitive, route


def task_model_role(task: dict, *, context_fit_plan: object = None) -> str:
    """Resolve the acting role alone, without reading accounts or checking subscription pins."""
    return _acting_task_role(task, context_fit_plan)[0]


def task_model_binding(task: dict, *, context_fit_plan: object = None,
                       overrides: dict | None = None, send_route: tuple[str, bool] | None = None,
                       settings: dict | None = None) -> tuple[str, str | None]:
    """Bind an acting call to its explicit role, active fit plan or frozen actor.

    Callers may pass their live owner's overrides; this pure projection never
    captures another task's ambient wait or turns an observed Auto account into a pin.
    A live inherited pin is read against the actual send or fit, not the supervisor's captured model.
    Owner work carrying a lead uses Auto, never Main's pin.
    """
    from ouroboros.route_choice import LEAD_ROLE

    role, actor_role, cognitive, route = _acting_task_role(task, context_fit_plan)
    choice = (overrides or {}).get(role, {})
    pin = choice.get("model_account_override", task.get("credential_profile_id"))
    if pin is None and role == LEAD_ROLE:
        pin = ""
    elif pin is None and role == actor_role and actor_role != "main":
        if followed := (cognitive or {}).get("follows_role"):
            from ouroboros.route_choice import following_route, live_route_scope

            with live_route_scope() if settings is None else nullcontext():
                model, local = (send_route if send_route is not None else (
                    following_route(followed) if settings is None else following_route(followed, read=lambda k: settings.get(k, ""))))
                raw_pin = str(model_role_option(MODEL_ACCOUNTS_KEY, followed, settings=settings, model=model, use_local=local) or "")
                from ouroboros.compatible_profiles import settings_pin; pin = settings_pin(raw_pin, (model, bool(local), raw_pin), acting_pin=True)
        else:
            pin = str((cognitive or route).get("credential_profile_id") or "")
            if pin and send_route is not None:
                _check_frozen_pin(*send_route, cognitive, route)
    return role, pin


def prepared_model_binding(task: dict, *, context_fit_plan: object = None,
                           overrides: dict | None = None, send_route: tuple[str, bool] | None = None,
                           settings: dict | None = None) -> tuple[str, str | None]:
    """``task_model_binding`` for sizing, restoration and pricing: an unfit pin prepares as Auto; sends still refuse."""
    from ouroboros.llm_attempt import ConnectionUnavailable

    try:
        return task_model_binding(task, context_fit_plan=context_fit_plan, overrides=overrides,
                                  send_route=send_route, settings=settings)
    except ConnectionUnavailable:
        return task_model_role(task, context_fit_plan=context_fit_plan), ""


def _check_frozen_pin(model: str, use_local: bool, cognitive: dict, route: dict) -> None:
    """A captured pin names an account of the subscription it was captured with. A switch check or send on another
    subscription source or engine refuses as a Settings pin does; it never becomes Auto. Other routes take no account."""
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.provider_models import parse_model_route, subscription_binding_mismatch

    actual = parse_model_route(model, use_local=use_local)
    captured = (parse_model_route(cognitive["model"], use_local=cognitive["use_local_model"]) if cognitive
                else parse_model_route(str(route.get("target_id") or "")))
    if actual.kind == "claudexor" and (reason := subscription_binding_mismatch(actual, captured)):
        raise ConnectionUnavailable(model[:120], reason)


def route_binding(model: str, use_local: bool, role: str, *,
                  overrides: dict | None = None) -> tuple[str, bool, str]:
    """Actual route after a wait-card switch, with its explicit account or the source-bound role pin.

    Empty means Auto for a subscription and no account for an API/local route; a receipt cannot pin Auto.
    """
    from ouroboros.provider_models import provider_for_model

    chosen = (overrides or {}).get(role) or {}
    model, use_local = str(chosen.get("model", model) or ""), bool(chosen.get("use_local", use_local))
    account = chosen.get("model_account_override")
    if account is None:
        account = model_role_option(MODEL_ACCOUNTS_KEY, role, model=model, use_local=use_local) if role else ""
    if provider_for_model(model, use_local=use_local) != "claudexor":
        account = ""
    return model, use_local, str(account or "").strip()


def kept_route_binding(model: str, use_local: bool, role: str, *, overrides: dict | None = None) -> tuple:
    """``route_binding`` of a refusal kept by value; ``()`` if the saved pin no longer applies."""
    from ouroboros.llm_attempt import ConnectionUnavailable
    try: return route_binding(model, use_local, role, overrides=overrides)
    except ConnectionUnavailable: return ()


def task_processing_preference(task: dict, *, model_role: str = "", override: str | None = None,
                              route: object = None, primary_role: str = "") -> str:
    """Capture the actor's intent; an unconfigured fallback keeps it (a lead uses the default, never Main's).

    A root's own tier (``metadata.processing``: its room's, or the owner's card act) answers for its own
    calls on any route, a fallback row's included, so its card's promise holds. A nanny's frozen cognition
    and a configured row keep theirs. Without one (none, or the decided Default) the default resolution
    stands: an authored fallback tier, else the tier of the work's primary role. A tier confirmed for one
    destination answers only for a send bound to it: ``route`` names that send's destination
    (``route_choice.task_processing``, which also holds what a destination without a named profile still needs;
    ``send_processing_preference`` passes it), and a reader that names none takes the default resolution."""
    if override is not None:
        return resolve_processing_preference(override=override)
    from ouroboros.route_choice import task_processing
    from ouroboros.supervisor_route import supervisor_binding

    cognitive, supervisor_role = supervisor_binding(task)
    metadata = task.get("task_metadata", task.get("metadata", {}))
    metadata = metadata if isinstance(metadata, dict) else {}
    actor = task.get("configured_subagent", metadata.get("configured_subagent", {}))
    actor = actor if isinstance(actor, dict) else {}
    actor_id = str(actor.get("selected_subagent_id") or "")
    role = model_role or task_model_role(task)
    if role.startswith("fallback:"):
        frozen_role = supervisor_role or (f"subagent:{actor_id}" if actor_id and (actor.get("route") or {}).get("kind") == "api_model" else "")
        # A root's explicit work choice outranks the fallback row; a configured child keeps its frozen binding.
        explicit = ("" if frozen_role else task_processing(metadata, route)) or model_role_option(MODEL_PROCESSING_PREFERENCES_KEY, role)
        if explicit:
            return resolve_processing_preference(override=str(explicit))
        # The acting fallback is not the admitted role. A wake still follows Consciousness, for example.
        origin = {**task, "model_role": ""} if str(task.get("model_role") or "").startswith("fallback:") else task
        role = frozen_role or primary_role or task_model_role(origin)
        if role.startswith("fallback:"):  # legacy record with no separate primary role
            role = "main"
    if supervisor_role and role == supervisor_role:
        return resolve_processing_preference(override=cognitive["processing_preference"])
    if actor_id and role == f"subagent:{actor_id}":
        # Missing in a historical snapshot means captured legacy behavior.
        from ouroboros.subagent_runtime import run_processing

        return resolve_processing_preference(override=run_processing(actor))
    return task_processing(metadata, route) or resolve_processing_preference(role)


def send_processing_preference(task_metadata: object, model: str, use_local: bool, role: str, *,
                               overrides: dict | None = None, account: str | None = None) -> str:
    """The tier one send of this work asks: its resolution (``task_processing_preference``) for the destination that
    send is bound to (``kept_route_binding``: a pin of another source binds none, and the send refuses it). The round's
    own call, its wrap-up and a letter's candidate all ask through here, so a tier confirmed for one destination is
    asked of that one alone."""
    eff_overrides = ({**(overrides or {}), role: {**((overrides or {}).get(role) or {}), "model_account_override": str(account)}}
                     if account is not None else overrides)
    return task_processing_preference(
        {"task_metadata": task_metadata}, model_role=role,
        route=lambda: kept_route_binding(str(model or ""), bool(use_local), role, overrides=eff_overrides))


def served_work_role(task_metadata: object, role: str) -> str:
    """The role whose work a send of ``role`` serves: a fallback row's (``fallback:N``) is the work's own binding (a
    legacy record's: Main), any other is itself; the built-in lane's template switch follows it (``llm_local``). A fresh
    start's plan counts as that role by its task's own metadata (``context_fit.build_context_fit_plan``); a restored
    start, whose send reads ``ToolContext.task_metadata``, takes no count (``context_measurement.cold_start_witness``)."""
    if not str(role or "").startswith("fallback:"):
        return str(role or "")
    admitted = task_model_role({"task_metadata": task_metadata})
    return "main" if admitted.startswith("fallback:") else admitted


def send_processing_options(task_metadata: object, model: str, use_local: bool, role: str, *,
                            overrides: dict | None = None, account: str | None = None) -> dict:
    """Request options for one send. The API condition is checked on the exact target, not one resolved earlier.

    A fallback row's send (``fallback:N``) also names the role whose work it serves (``work_role``: the work's own
    binding, as its tier is), for the built-in lane's template switch (``llm_local.work_of_the_mind``)."""
    from ouroboros.route_choice import PROCESSING_KEY, processing_snapshot

    tier = send_processing_preference(task_metadata, model, use_local, role, overrides=overrides, account=account)
    options = {"processing_preference": tier}
    if str(role or "").startswith("fallback:"):
        options["work_role"] = served_work_role(task_metadata, role)
    if tier == "ultrafast" and isinstance(task_metadata, dict):
        carrier = processing_snapshot(task_metadata.get(PROCESSING_KEY)) or {}
        if carrier.get("connection"):
            ordinary = task_processing_preference({"task_metadata": task_metadata}, model_role=role)
            options["processing_connection"] = (carrier["connection"], ordinary)
    return options


def processing_on_target(target: Mapping, tier: str | None, connection: tuple[str, str] | None) -> str | None:
    """A carried API tier must not follow the chip or move to a different resolved connection."""
    if connection and tier == "ultrafast" and target.get("dispatch_account") != connection[0]:
        return connection[1]
    return tier


def send_binding_options(account: str | None, tier: str | None, connection: tuple[str, str] | None) -> dict:
    """Bind a logical send's account and tier together; their transport still verifies the actual recipient."""
    return {"model_account_override": account, "processing_preference": tier,
            **({"processing_connection": connection} if connection else {})}


def moved_send_processing_options(task_metadata: object, captured: object, model: str, use_local: bool, role: str, *,
                                  overrides: dict | None = None, account: str | None = None) -> dict:
    """Keep the captured tier unless the wait card moved a destination-bound send: then resolve for its new route."""
    from ouroboros.route_choice import PROCESSING_KEY, processing_snapshot

    carrier = processing_snapshot(task_metadata.get(PROCESSING_KEY)) if isinstance(task_metadata, dict) else None
    if not carrier or "route" not in carrier:
        return {"processing_preference": captured}
    return send_processing_options(task_metadata, model, use_local, role, overrides=overrides, account=account)


_CATALOG_MAIN_REVIEW_ROLE = "reviewer:catalog:main"  # ':' cannot occur in a stored catalog id


def reviewer_model_role(slot_id: str, subagent_id: str = "") -> str:
    """A frozen seat's send role; only the direct Main seat keeps the legacy ``reviewer:main`` spelling."""
    return _CATALOG_MAIN_REVIEW_ROLE if slot_id == subagent_id == "main" else f"reviewer:{slot_id}"


def _persisted_role(role: str) -> tuple[str, str]:
    """A wait card persists the configured row, or Main's role for the built-in reviewer without a row."""
    if role == _CATALOG_MAIN_REVIEW_ROLE:
        return "reviewer", "main"
    family, _, identity = role.partition(":")
    return ("main", "") if (family, identity) == ("reviewer", "main") else (family, identity)


def model_role_local_key(family: str) -> str:
    """A role family's separate locality setting, or empty when its slot text carries the lane."""
    key = f"USE_LOCAL_{family.upper()}"
    return key if key in SETTINGS_DEFAULTS else ""


def saved_model_role_binding(role: str, model: str, use_local: bool, pin: str) -> tuple[str, bool, str]:
    """A committed wait-card choice as the live slot watcher reads it, without changing the command."""
    from ouroboros.provider_models import parse_model_route

    if use_local and not model_role_local_key(_persisted_role(role)[0]):
        model = parse_model_route(model, use_local=True).model
    return model, use_local, pin


def model_role_setting_keys(role: str) -> tuple[str, ...]:
    """The settings keys a wait card's persistence of ``role`` authors, as ``apply_model_role_override`` sets them: the
    role's model, its own locality (the fallbacks share Settings' one) and its account choice, Auto too, in the account
    map with every other role's entry as in force; none for a catalog row's role."""
    family = _persisted_role(role)[0]
    key, local_key = MODEL_ROLE_SETTINGS.get(family, ""), model_role_local_key(family)
    local = (local_key,) if local_key and family != "fallback" else ()
    return (key, *local, MODEL_ACCOUNTS_KEY) if key else ()


def apply_model_role_override(settings: dict, *, role: str, model: str,
                              credential_profile_id: str, use_local: bool) -> dict:
    """Apply explicit wait-card persistence to one role; never infer it from a model.

    The gateway owns locking and writes. A ``reviewer:<id>`` or ``subagent:<id>``
    role names ONE catalog row by its stored id (a review pool seat's identity is
    its row), and the override changes that row's route — its mark, delivery,
    effort and every other field stay as the owner saved them. A model on another
    computer is saved only for Main, as Settings saves it (``remote_placement.remote_route_error``,
    judged on this choice alone): an agent's computer is its own setting. A role or row without a local
    box keeps its lane in its label, so it cannot hold a network id that ends in that label.
    """
    from ouroboros.provider_models import provider_for_model, parse_claudexor_model
    from ouroboros.remote_placement import remote_route_error

    if not isinstance(model, str) or not model.strip():
        raise ValueError("A model is required")
    if not isinstance(credential_profile_id, str) or not isinstance(use_local, bool):
        raise ValueError("Account and local routing must be explicit")
    model, pin = model.strip(), credential_profile_id.strip()
    subscription = provider_for_model(model, use_local=use_local) == "claudexor"
    if subscription:
        parse_claudexor_model(model)
    if pin and not subscription:
        raise ValueError("An account pin requires a managed model source")
    result = copy.deepcopy(settings)
    family, identity = _persisted_role(role)
    local_key = model_role_local_key(family)
    routed_model = model if local_key else own_lane_text(model, use_local)
    if not routed_model:
        raise ValueError(f"{model!r} ends in “ (local)”, which this setting reads as this computer's runtime; "
                         "change the model for this task only.")
    if family in MODEL_ROLE_SETTINGS:
        key = MODEL_ROLE_SETTINGS[family]
        route_settings = {key: model, local_key: use_local} if local_key else {key: model}
        if error := remote_route_error(route_settings):
            raise ValueError(error)
        accounts, _ = normalize_model_role_options(MODEL_ACCOUNTS_KEY, result.get(MODEL_ACCOUNTS_KEY))
        if family == "fallback":
            values = _parse_model_list(result.get(key, ""))
            if not identity.isdigit() or int(identity) >= len(values):
                raise ValueError("The selected fallback role no longer exists")
            shared_local = result.get("USE_LOCAL_FALLBACK", SETTINGS_DEFAULTS["USE_LOCAL_FALLBACK"])
            if use_local != (shared_local is True or shared_local == "true"):
                raise ValueError("Local applies to all fallbacks in Settings. Change it only for this task, or edit Models.")
            index = int(identity)
            values[index] = model
            pins = list(accounts.get("fallback", []))
            pins.extend([""] * max(0, len(values) - len(pins)))
            pins[index] = pin
            result[key], accounts[family] = ", ".join(values), pins
        else:
            if identity:
                raise ValueError("Unknown model role")
            result[key], accounts[family] = routed_model, pin
        if local_key and family != "fallback":
            result[local_key] = use_local
        result[MODEL_ACCOUNTS_KEY] = normalize_model_role_options(MODEL_ACCOUNTS_KEY, accounts)[1]
        return result
    from ouroboros.configured_subagents import normalize_configured_subagents, configured_subagents_dict

    if family == "lead":
        raise ValueError("This work's model has no Settings slot; change the model for this work only.")
    if family not in ("reviewer", "subagent"):
        raise ValueError("Unknown waiting model role")
    roster = configured_subagents_dict(normalize_configured_subagents(result.get("OUROBOROS_SUBAGENTS"))[0])
    actor = next((item for item in roster["items"] if item["subagent_id"] == identity), None)
    if actor is None:
        if family == "reviewer":
            from ouroboros.reviewer_slot_config import review_pool_rows

            handles = ", ".join(row.slot_id for row in review_pool_rows(result)) or "empty"
            raise ValueError(f"The selected reviewer no longer exists (the review pool is: {handles})")
        raise ValueError("The selected task agent no longer exists")
    if family == "subagent" and (actor.get("route") or {}).get("kind") == "agent_session":
        raise ValueError("This supervisor inherited cognition; switch for this task only, or select an API-model supervisor row to persist its model.")
    actor["route"] = {"kind": "api_model", "target_id": routed_model, "credential_profile_id": pin}
    if error := remote_route_error({"OUROBOROS_SUBAGENTS": {"enabled": True, "items": [actor]}}):
        raise ValueError(error)
    actor.pop("access", None)  # Native/API rows have no session access profile.
    result["OUROBOROS_SUBAGENTS"] = normalize_configured_subagents(roster)[1]
    return result


@dataclasses.dataclass(frozen=True, slots=True)
class ResolvedModelTarget:
    """One fully RESOLVED model destination — the output of route resolution (ABI-4).

    Constructed ONLY at the existing resolution seams (the cross-model fallback
    ladder, the reviewer model lists, the delegated-route parse) — see
    ``provider_models.resolve_model_target`` — and consumed downstream as a
    value, never re-parsed from a comma/at string. Absent facts are typed
    sentinels (``""`` / ``0``), never None-vs-missing ambiguity. Deliberately
    NO pricing fields: cost stays with the provider-route pricing SSOT
    (hardcoded price tables remain banned).
    """

    # Exact provider model id, e.g. "anthropic/claude-sonnet-4.6" or "openai::gpt-5.6-sol".
    model_id: str
    # Resolved transport lane: "openrouter" | "openai" | ... | "local" for API
    # routes (``provider_for_model`` vocabulary), or the OPAQUE harness route id
    # on delegated agent-session lanes (never interpreted — AGENTS.md).
    provider_route: str
    # Which configured credential/profile serves the call ("" = the provider default).
    credential_ref: str = ""
    # Normalized reasoning-effort label ("" when N/A at this seam).
    effort: str = ""
    # Tokens; 0 = unknown (fail-open per the cost-unknown rule — windows stay
    # Capability Evidence's fact, this seam never probes for one).
    context_window: int = 0


def _parse_model_list(value: str) -> list[str]:
    return [item.strip() for item in str(value or "").split(",") if item.strip()]


def _main_model() -> str:
    return (
        str(runtime_setting("OUROBOROS_MODEL", "") or "").strip()
        or str(SETTINGS_DEFAULTS["OUROBOROS_MODEL"])
    )


def get_light_model() -> str:
    """Light slot; empty falls back to Main (heavy/consciousness stay empty->main)."""
    return str(runtime_setting("OUROBOROS_MODEL_LIGHT", "") or "").strip() or _main_model()


def safety_route(read=None) -> tuple[str, bool]:
    """The Supervisor's effective model and lane, from the same choice for a document and a live send; a local
    lane's model goes without the label a followed slot may carry."""
    from ouroboros.route_choice import _runtime, following_route

    model, local = following_route("safety", read=_runtime if read is None else read)
    return (model.removesuffix(" (local)") if local else model), local


@dataclasses.dataclass
class SafetySlotWatch:
    """The selected or last applied Safety slot, distinct from a local fallback it might send to."""

    binding: tuple[str, bool, str]


SAFETY_SLOT_WATCH: ContextVar[SafetySlotWatch | None] = ContextVar("safety_slot_watch", default=None)


@contextmanager
def safety_slot_watch(watch: SafetySlotWatch | None):
    token = SAFETY_SLOT_WATCH.set(watch)
    try:
        yield
    finally:
        SAFETY_SLOT_WATCH.reset(token)


def apply_wait_rebind(kwargs: Mapping, binding: tuple[str, bool, str], *, explicit: bool = False,
                      ignored_slot: tuple = ()) -> dict:
    """Project a moved slot or an accepted Switch. Switch keeps the call's captured tier and caller-owned options."""
    from ouroboros.compatible_profiles import is_acting_round_call, merge_exclusions, settings_pin
    model, local, account = binding
    role = str(kwargs.get("model_role") or "")
    prev = kwargs.get("model_account_override")
    ignored = () if explicit else merge_exclusions(ignored_slot, getattr(prev, "ignored_slot", ()))
    restore_none = prev is None or bool(getattr(prev, "restore_none", False))
    updated = {**kwargs, "model": model, "use_local": local}
    if explicit:
        updated["model_account_override"] = str(account)
    elif "model_account_override" in updated or account or ignored:
        updated["model_account_override"] = settings_pin(
            account, (model, bool(local), account), restore_none=restore_none, ignored_slot=ignored,
            acting_pin=getattr(prev, "acting_pin", None) if getattr(prev, "acting_pin", None) is not None else (is_acting_round_call(role) if role else None))
    if not explicit and "processing_preference" in updated:
        updated["processing_preference"] = resolve_processing_preference(role, model=model, use_local=local)
    if role == "safety" and not explicit and (watch := SAFETY_SLOT_WATCH.get()) is not None:
        watch.binding = binding  # Advance the baseline only after preparing the replacement request.
    return updated


def get_safety_model() -> str:
    """The Safety Supervisor's model labelled for display; a sender takes the pair itself."""
    return local_lane_label(*safety_route())


def get_heavy_model() -> str:
    """Return the heavy (strong acting/coding) lane slot; empty falls back to
    OUROBOROS_MODEL. Renamed from the legacy code slot."""
    return str(runtime_setting("OUROBOROS_MODEL_HEAVY", "") or "").strip() or _main_model()


def get_vision_model() -> str:
    """Return the vision/caption model slot; empty falls back to OUROBOROS_MODEL."""
    return str(runtime_setting("OUROBOROS_MODEL_VISION", "") or "").strip() or _main_model()


def local_lane_label(model: object, use_local: bool) -> str:
    """``model`` as shown: labelled ``" (local)"`` once on our local lane."""
    text = str(model or "").strip()
    return f"{text} (local)" if text and use_local and not text.endswith(" (local)") else text


def own_lane_text(model: object, use_local: bool) -> str:
    """``model`` as a place without a local box saves it (an agent row, Vision's or the Supervisor's own slot), where
    the label is the lane: "" for a network id that itself ends in the label, which such a place would run locally."""
    text = local_lane_label(model, use_local)
    return text if use_local or not text.endswith(" (local)") else ""


def get_image_input_mode() -> str:
    raw = str(runtime_setting("OUROBOROS_IMAGE_INPUT_MODE", SETTINGS_DEFAULTS["OUROBOROS_IMAGE_INPUT_MODE"]) or "").strip().lower()
    return raw if raw in {"auto", "caption", "inline", "off"} else "auto"


def parse_fallback_chain() -> list[str]:
    """Parse the raw ordered cross-model fallback chain — SSOT for every consumer
    (resilience walk, pricing categorization, credentialed-model resolution).

    Reads OUROBOROS_MODEL_FALLBACKS as the settings document reads now (``route_choice``): a saved
    blank is "no cross-model fallback" and an unauthored slot its proposal. Only a process with no
    document, where the key is absent (never projected), reads the legacy singular
    OUROBOROS_MODEL_FALLBACK (env-only back-compat, never a settings value). No dedup, no active-model
    drop, and NO SETTINGS_DEFAULTS injection."""
    modern = runtime_setting("OUROBOROS_MODEL_FALLBACKS")
    raw = str((runtime_setting("OUROBOROS_MODEL_FALLBACK", "") if modern is None else modern) or "").strip()
    return [m.strip() for m in _parse_model_list(raw) if str(m or "").strip()]


def get_fallback_models(active_model: str = "") -> list[str]:
    """Return the ordered cross-model resilience CHAIN (deduped, with the active model
    removed so a benchmark all-slots-one-model setup collapses the chain to a no-op)."""
    out: list[str] = []
    seen = set()
    active = str(active_model or "").strip()
    for m in parse_fallback_chain():
        if m and m != active and m not in seen:
            seen.add(m)
            out.append(m)
    return out


# v6.39 slot rename-alias migration (same shape as the retention-key rename):
# OUROBOROS_MODEL_CODE -> _HEAVY, USE_LOCAL_CODE -> USE_LOCAL_HEAVY,
# OUROBOROS_MODEL_FALLBACK -> _FALLBACKS.
_LEGACY_SLOT_RENAMES = (
    ("OUROBOROS_MODEL_CODE", "OUROBOROS_MODEL_HEAVY"),
    ("OUROBOROS_VISION_MODEL", "OUROBOROS_MODEL_VISION"),
    ("USE_LOCAL_CODE", "USE_LOCAL_HEAVY"),
    ("OUROBOROS_MODEL_FALLBACK", "OUROBOROS_MODEL_FALLBACKS"),
)


def migrate_legacy_slot_keys(settings: dict) -> dict:
    """In-place settings migration, applied BEFORE defaults are merged.

    Preserves a stored value (never orphans an owner customization), then drops the legacy
    key. One step of ``config.normalize_settings_raw``, the raw-stage seam every settings
    reader applies (``load_settings``, the owner reader and the Colab builder alike).
    (ABI 7.0/ABI-10: the singular scope-review pin promotion is gone — both
    comma spellings are retired settings keys, purged before this runs.)"""
    for _old, _new in _LEGACY_SLOT_RENAMES:
        if _new not in settings and _old in settings:
            settings[_new] = settings[_old]
        settings.pop(_old, None)
    return settings


def get_consciousness_model() -> str:
    """Return the high-horizon background-consciousness model slot."""
    return str(runtime_setting("OUROBOROS_MODEL_CONSCIOUSNESS", "") or "").strip() or _main_model()
