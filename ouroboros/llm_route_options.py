"""OpenRouter request options shared by route selection and final wire preparation.

The dispatcher and the physical send compare the same work binding, owner settings
and provider filters. Neither needs to import the other to compose those filters.
"""
from __future__ import annotations

import contextlib
import contextvars
import copy
import json
from typing import Any, Dict, Mapping, Optional, Tuple

from ouroboros.config import runtime_setting
from ouroboros.openrouter_routing import OPENROUTER_PROVIDER_PRESETS as _OR_PROVIDER_PRESETS


_WORK_ROUTE_OPTIONS: contextvars.ContextVar = contextvars.ContextVar("llm_routing_work_route_options", default=None)


@contextlib.contextmanager
def with_work_route_options(
    route_options: Optional[Mapping[str, Any]],
    *,
    route: str = "",
    by: str = "mind",
    runtime_mode: str = "",
):
    """Bind work-local or per-child OpenRouter ``route_options`` (and optional authority/mode) for ``route``."""
    bound_opts = copy.deepcopy(dict(route_options)) if route_options is not None else None
    token = _WORK_ROUTE_OPTIONS.set((
        str(route or "").strip(),
        bound_opts,
        str(by or "mind").strip(),
        str(runtime_mode or "").strip(),
    ))
    try:
        yield
    finally:
        _WORK_ROUTE_OPTIONS.reset(token)


def current_work_route_binding(route: str = "") -> Tuple[Optional[Dict[str, Any]], str, str]:
    """Return ``(options_or_None, by, runtime_mode)`` matching ``route`` (empty route matches unbound work)."""
    bound = _WORK_ROUTE_OPTIONS.get()
    if not isinstance(bound, tuple) or len(bound) < 2:
        return None, "mind", ""
    bound_route = bound[0]
    opts = bound[1]
    by = str(bound[2] if len(bound) >= 3 else "mind") or "mind"
    rt_mode = str(bound[3] if len(bound) >= 4 else "") or ""
    if opts is None:
        return None, by, rt_mode
    if not bound_route:
        return copy.deepcopy(opts), by, rt_mode
    from ouroboros.serving_preferences import canonical_route_key

    if canonical_route_key(bound_route) == canonical_route_key(route):
        return copy.deepcopy(opts), by, rt_mode
    return None, "mind", rt_mode


def current_work_route_options(route: str = "") -> Optional[Dict[str, Any]]:
    """Return active work-local ``route_options`` matching ``route``, or ``None``."""
    opts, _by, _rt = current_work_route_binding(route)
    return opts


def openrouter_host_pins(model: str, messages: Optional[list] = None) -> Dict[str, Any]:
    """Protocol-level host pins for an OpenRouter call (shared by pre-checks and send dispatch)."""
    from ouroboros.reasoning_artifacts import sealed_reasoning_is_portable, transcript_has_sealed_reasoning

    norm = str(model or "").strip().lstrip("~")
    if "::" in norm:
        norm = norm.split("::", 1)[1].strip().lstrip("~")
    pins: Dict[str, Any] = {"require_parameters": True} if norm.startswith("anthropic/") else {}
    pin_fallbacks = (
        not sealed_reasoning_is_portable(norm)
        if messages is None
        else transcript_has_sealed_reasoning(messages, norm)
    )
    if pin_fallbacks:
        pins["allow_fallbacks"] = False
    return pins


ROUTING_RULE_SHAPE = f"must be a preset ({', '.join(_OR_PROVIDER_PRESETS)}), a JSON object, or off for no rule."


def routing_rule(raw: Any) -> Optional[Dict[str, Any]]:
    """One routing value: a preset name, raw JSON object text, or an object (copied); ``{}`` where none is given or a word
    says so, None for one nobody can use (a brace lost, a preset misspelled, a host's bare name)."""
    if isinstance(raw, dict):
        return copy.deepcopy(raw)
    if not isinstance(raw, (str, type(None))):
        return None
    raw = (raw or "").strip()
    if raw.lower() in {"", "0", "false", "no", "off", "none", "null"}:
        return {}
    preset = _OR_PROVIDER_PRESETS.get(raw.lower())
    if preset is not None:
        return dict(preset)
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _or_provider_value(raw: Any) -> Dict[str, Any]:
    """``routing_rule`` for whoever only describes a route; a request under an unusable one does not leave."""
    return routing_rule(raw) or {}


def unusable_owner_rule(connection_routing: Any = None) -> str:
    """Why what this rule governs (chat, web search, video) does not leave for OpenRouter while ``OUROBOROS_OR_PROVIDER``,
    or the connection's own rule, holds what nobody can use, "" otherwise. A save refuses such a value; a launch variable or
    a hand-edited file can still bring one, and taken for "no rule" it would send my human's words where they may have said
    never to send them."""
    where = ("provider_routing of this connection" if routing_rule(connection_routing) is None else
             "OUROBOROS_OR_PROVIDER" if routing_rule(runtime_setting("OUROBOROS_OR_PROVIDER")) is None else "")
    return where and (f"The provider rule in {where} can't be read, and it may limit who receives your messages, so no "
                      f"conversation, web search or video is sent to OpenRouter under it. It {ROUTING_RULE_SHAPE} Correct it "
                      "in settings.json, or where Ouroboros is launched.")


def _resolve_or_provider(connection_routing: Any = None) -> Dict[str, Any]:
    """Resolve ``OUROBOROS_OR_PROVIDER`` (a preset name or a raw JSON object) into an
    OpenRouter ``provider`` routing dict, with a connection's own ``provider_routing``
    (same vocabulary) merged over it for that connection's requests only.
    Empty/unset -> ``{}`` (no routing); so is an unusable value here, and ``unusable_owner_rule`` stops its sends."""
    return {**_or_provider_value(runtime_setting("OUROBOROS_OR_PROVIDER")),
            **_or_provider_value(connection_routing)}


def openrouter_chat_routing(target: Mapping[str, Any], messages: Optional[list], *, drive_root: Any = None,
                            tools: Any = None, reply_tokens: int = 0, parameters: frozenset = frozenset(),
                            mind: bool = True, processing_mode: Optional[str] = None, input_counts=None,
                            catalog=None) -> Dict[str, Any]:
    """Chat provider filters composed through the single OpenRouter composer.

    Authority precedence:
    - Outside Cyber Pro: ``host protocol pins > owner Settings floor > owner_words > mind``
      (work-local replaces standing within mind authority).
    - Inside Cyber Pro: ``host protocol pins > owner_words > mind`` over inherited Settings defaults.
    - Fork 2B: standing preferences in ``state/serving_preferences.json`` apply to every call matching exact ``(connection, model)``.

    A pricing projection without a transcript (None) bounds both possible sends: a continuity
    pin can widen Flex's price pool unless this family can replay even sealed reasoning anywhere.
    The adapter supplies its send copy with its tools, sent ``parameters`` and reply allowance: a mind layer whose
    pool serves that request worse than the owner's route yields for it (``openrouter_serving_fit.serving_shortfall``,
    counted and bounded as the send counts and bounds them). ``mind=False``: the owner's route a budget is planned on.
    OpenRouter publishes the accepted fields per endpoint at ``/api/v1/models/{author}/{slug}/endpoints``.
    The ``anthropic/`` ``require_parameters`` pin rests on that list (undated; declared in
    ``tests/test_model_name_invariance.py``). If stale: excess filtering narrows failover; a
    missing filter lets an endpoint drop or refuse fields.
    """
    from ouroboros.config import get_runtime_mode
    from ouroboros.model_slots import resolve_processing_preference
    from ouroboros.openrouter_routing import compose_openrouter_routing_for_dispatch, merge_owner_words_layers
    from ouroboros.openrouter_serving_fit import comparison_fields
    from ouroboros.runtime_mode_policy import mode_has_unrestricted_agency
    from ouroboros.serving_preferences import (
        UNREADABLE, attach_mind_layer_shed_context, canonical_route_key, prepare_dispatch_refusal_layers,
        stamp_refusal_drop_provenance,
    )

    model = str(target.get("resolved_model") or target.get("model") or "").strip().lstrip("~")
    route_model = str(target.get("usage_model") or (target.get("capability_route") or {}).get("model") or model)
    pins = openrouter_host_pins(model, messages)

    owner_floor = _resolve_or_provider(target.get("provider_routing"))
    route_key = canonical_route_key(route_model)
    ctx_work_opts, ctx_work_by, ctx_rt_mode = current_work_route_binding(route_key)
    if target.get("work_route_options") is not None:
        work_opts, work_by = copy.deepcopy(target["work_route_options"]), str(target.get("work_route_options_by") or "mind").strip() or "mind"
    else:
        work_opts, work_by = ctx_work_opts, ctx_work_by
    conn_rev, owner_words_opts, standing_opts, work_opts, standing_refused, work_refused = prepare_dispatch_refusal_layers(
        route_model, route_key, target, drive_root=drive_root, work_opts=work_opts, work_by=work_by)
    if unusable := unusable_owner_rule(target.get("provider_routing")):  # said like a preference nobody could read: a request with it does not leave
        standing_refused = {"code": UNREADABLE, "message": unusable}
    if not mind:  # the mind's layers may yield at the send: a planned budget never rests on them
        standing_opts, work_opts = None, work_opts if work_by == "owner_words" else None
    # Fast path preserving legacy owner-authored OpenRouter dicts byte-for-byte; its provenance is
    # the composer's (a Settings value the pin repeats keeps its name beside the pin).
    if not owner_words_opts and not standing_opts and work_opts is None:
        provenance = {key: "host_pin" for key in pins}
        for key, value in owner_floor.items():
            provenance[key] = "owner_settings+host_pin" if key in pins and pins[key] == value else provenance.get(key, "owner_settings")
            pins.setdefault(key, value)
        stamp_refusal_drop_provenance(provenance, standing_refused, work_refused)
        if isinstance(target, dict):
            target["_routing_provenance"] = provenance
            attach_mind_layer_shed_context(target, route_model=route_model, route_key=route_key, conn_rev=conn_rev,
                drive_root=drive_root, composed_provider=pins, owner_baseline_provider=pins, eff_work_mind=None, standing_opts=None)
        return pins

    # Work-scoped verified owner_words merge with non-conflicting standing owner_words (Fork 1A/2B)
    # and suppress mind standing ({} != None) so mind preferences cannot veto owner_words.
    eff_owner_words, eff_work_mind = (merge_owner_words_layers(owner_words_opts, work_opts), {}) if work_by == "owner_words" and work_opts is not None else (owner_words_opts, work_opts)
    effective_mode = str(target.get("effective_runtime_mode") or ctx_rt_mode or get_runtime_mode() or "").strip()
    proc_mode = processing_mode if processing_mode is not None else str((target["processing_preference"] if "processing_preference" in target else resolve_processing_preference()) or "").strip()
    common = dict(route_model=route_model, route_key=route_key, host_pins=pins, owner_floor=owner_floor,
                  owner_words_options=eff_owner_words, cyber_pro=mode_has_unrestricted_agency(effective_mode),
                  processing_mode=proc_mode, catalog=catalog)
    composed = compose_openrouter_routing_for_dispatch(
        **common, standing_options=standing_opts, work_options=eff_work_mind,
        **comparison_fields(target, messages, tools, reply_tokens, parameters, counts=input_counts))
    if isinstance(target, dict):
        prov = dict(composed.provenance)
        stamp_refusal_drop_provenance(prov, standing_refused, work_refused)
        target["_routing_provenance"] = prov
        base_prov = compose_openrouter_routing_for_dispatch(**common, standing_options=None, work_options=None).provider if (eff_work_mind or standing_opts) else composed.provider
        attach_mind_layer_shed_context(target, route_model=route_model, route_key=route_key, conn_rev=conn_rev,
            drive_root=drive_root, composed_provider=composed.provider, owner_baseline_provider=base_prov,
            eff_work_mind=eff_work_mind, standing_opts=standing_opts, provenance=prov)
    return composed.provider


# --- Subscription pin provenance and wait-revalidation helpers (call-local, no shared waiter state) ---

from ouroboros.compatible_profiles import (  # noqa: E402
    _SettingsBindingPin as _SettingsBindingPin, _exclusion_role, _filter_self_exclusion, _ignored_switch_stands,
    _row_unapplied_exclusion, _same_route_dest, _switch_may_be_saved, _switch_slot_from_row,
    carried_excluded_pin as carried_excluded_pin, carried_fallback_route as carried_fallback_route,
    carried_ignored_slot, carry_excluded_pin, check_active_forced_retry_after, clear_carried_excluded_pin,
    drain_owed_custody, exclusion_slots, exclusion_stands, is_acting_round_call, merge_exclusions,
    publish_wait_entry as publish_wait_entry, reconcile_dispatch_pin, resolve_wait_exit as resolve_wait_exit,
    same_route_binding, settings_pin, slot_is_excluded, standing_carried_pin as standing_carried_pin, watch_guard_slot,
)


def _checks_followed_route(waiter: Any, role: str, *, round_wake: bool | None = None) -> bool:
    """Whether this call belongs to the task's followed round rather than an independent helper slot."""
    if waiter is None:
        return False
    from ouroboros.route_choice import _HELPER_SLOT_ROLES, follows

    if is_acting_round_call(role, round_wake=round_wake):
        return True
    if role in _HELPER_SLOT_ROLES or role == "heavy":
        return False
    return bool(follows(getattr(getattr(waiter, "tool_context", None), "route_choice", None)))


def _helper_call_follows_settings(waiter: Any, role: str, *, round_wake: bool | None = None) -> bool:
    """Whether THIS call (not an acting round) is a Settings-following helper slot that may auto-rebind."""
    from ouroboros.route_choice import _helper_role_follows_settings

    return _helper_role_follows_settings(waiter, role) and not is_acting_round_call(role, round_wake=round_wake)


def wait_slot_followed(waiter: Any, role: str, model: str, use_local: bool, watch_state: Mapping[str, Any],
                       settings_origin: tuple | None, *, round_wake: bool) -> bool:
    """Call-local provenance: True only when THIS non-round helper call originated on Settings's live role slot."""
    if not _helper_call_follows_settings(waiter, role, round_wake=round_wake):
        return False
    if settings_origin is not None:
        return True
    se = watch_state.get("slot_entry")
    return se is not None and se[0] == role and _same_route_dest(se[1], (str(model or ""), bool(use_local)))


def _revalidates_verified(pin: Any, role: str) -> bool:
    """Whether a ``verified_retry`` pin must be revalidated against live Settings (Settings-derived or fallback)."""
    if not getattr(pin, "verified_retry", False):
        return False
    ignored = getattr(pin, "ignored_slot", ())
    return (getattr(pin, "settings_binding", None) is not None
            or role.startswith("fallback:") or any(str(item[0]).startswith("fallback:") for item in exclusion_slots(ignored)))


def reconcile_route_pin(route: dict | None, origin: tuple | None, *, usage: Any = None,
                        error: Any = None) -> tuple[dict | None, tuple | None]:
    """Reconcile projected route/origin with the physical request's ``requested_profile`` (preserving Auto ``""``)."""
    if route is None:
        return None, origin
    cx = ((usage if isinstance(usage, dict) else None) or getattr(error, "usage", None) or {}).get("claudexor")
    sent = (cx["requested_profile"] if isinstance(cx, dict) and "requested_profile" in cx
            else getattr(error, "requested_profile", None) if error is not None else None)
    if sent is None:
        return route, origin
    pin = str(sent or "")
    return {**route, "credential_profile_id": pin}, ((origin[0], origin[1], pin) if origin is not None else None)


def _raise_stale_verified_route(waiter: Any, role: str, watched_role: str, model: str, use_local: bool, *,
                                current_pin: str = "", round_wake: bool | None = None, pin: Any = None) -> None:
    """Called inside an active ``live_route_scope`` when a Settings-derived ``verified_retry`` pin ceased to stand.

    Wakes ``ROUTE_MOVED_WAKE`` on a moved followed/fallback route or a prepared Main account change (repeating
    Retry-After and account-specific fit), or attaches ``helper_rebind`` when a Settings-following helper moved.
    """
    from ouroboros.model_slots import kept_route_binding
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.route_choice import ROUTE_MOVED_WAKE, _slot_role_binding
    from ouroboros.usage_accounting import current_physical_attempt_context

    ignored = getattr(pin, "ignored_slot", ())
    if watched_role.startswith("fallback:") or (_checks_followed_route(waiter, role, round_wake=round_wake) and followed_route_moved(getattr(waiter, "tool_context", None), ignored_slot=ignored)):
        if waiter is not None and ignored:
            carry_excluded_pin(getattr(waiter, "tool_context", None), role, (str(model or ""), bool(use_local)), pin, acting=is_acting_round_call(role, round_wake=round_wake))
        raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
    if watched_role == role and _helper_call_follows_settings(waiter, role, round_wake=round_wake):
        current = _slot_role_binding(role)
        if current and not _same_route_dest(current, (str(model or ""), bool(use_local))):
            error = ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
            error.helper_rebind = current
            raise error
    if is_acting_round_call(role, round_wake=round_wake) or current_physical_attempt_context() is not None:
        live = kept_route_binding(str(model or ""), bool(use_local), watched_role)[2:]
        if live and live[0] != current_pin:
            if waiter is not None and ignored:
                carry_excluded_pin(getattr(waiter, "tool_context", None), role, (str(model or ""), bool(use_local)), pin, acting=is_acting_round_call(role, round_wake=round_wake))
            raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)


def send_account_pin(role: str, model: Any, override: Optional[str]) -> str:
    """Resolve the network send pin in one coherent Settings reading, stamping whether the followed slot moved."""
    from ouroboros.model_wait import ModelWaitInterrupted, current_model_wait
    if (waiter := current_model_wait()) is not None and (override is None or getattr(override, "settings_binding", None) is not None or getattr(override, "unsettled_provisional", False) or getattr(override, "ignored_slot", ())):
        override = reconcile_dispatch_pin(waiter, role, (str(model or ""), False), override, round_wake=is_acting_round_call(role), drain=False)
    if getattr(override, "unsettled_provisional", False):
        return override.strip()
    unresolved, revalidates = bool(getattr(override, "unresolved_hold", False)), _revalidates_verified(override, role)
    settings_wrapped = override is not None and getattr(override, "settings_binding", None) is not None
    if override is not None and not unresolved and not revalidates and not settings_wrapped:
        return override.strip()
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, model_role_option
    from ouroboros.route_choice import ROUTE_MOVED_WAKE, _slot_role_binding, following_moved, live_route_scope

    ignored = getattr(override, "ignored_slot", ())
    target_role = _exclusion_role(ignored, role)
    with live_route_scope():
        if unresolved:
            if revalidates and verified_retry_pin_stands(override, role):
                return override.strip()
            if ignored and exclusion_stands(override, role):
                carry_excluded_pin(getattr(waiter, "tool_context", None), role, (str(model or ""), False), override, acting=is_acting_round_call(role))
                raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
            try:
                model_role_option(MODEL_ACCOUNTS_KEY, target_role, model=model, use_local=False)
            except Exception as error:
                if _checks_followed_route(waiter, role) and following_moved(getattr(waiter, "tool_context", None)):
                    error._following_moved = True
                raise
            if waiter is not None and ignored:
                carry_excluded_pin(getattr(waiter, "tool_context", None), role, (str(model or ""), False), override, acting=is_acting_round_call(role))
            raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
        if revalidates:
            if verified_retry_pin_stands(override, role):
                return override.strip()
            _raise_stale_verified_route(waiter, role, target_role, str(model or ""), False, current_pin=override.strip(), pin=override)
        elif settings_wrapped:
            if _checks_followed_route(waiter, role) and followed_route_moved(getattr(waiter, "tool_context", None), ignored_slot=ignored):
                if ignored:
                    carry_excluded_pin(getattr(waiter, "tool_context", None), role, (str(model or ""), False), override, acting=is_acting_round_call(role))
                raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
            if _helper_call_follows_settings(waiter, role):
                current = _slot_role_binding(role)
                if current and not _same_route_dest(current, (str(model or ""), False)):
                    if _ignored_switch_stands(role, ignored):
                        return override.strip()
                    error = ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                    error.helper_rebind = current
                    raise error
            return override.strip()
        try:
            return model_role_option(MODEL_ACCOUNTS_KEY, target_role, model=model, use_local=False)
        except Exception as error:
            if _checks_followed_route(waiter, role) and following_moved(getattr(waiter, "tool_context", None)):
                error._following_moved = True
            raise


def route_projection_pin(context: Any, role: str, model: str, use_local: bool, account: Optional[str], *,
                         round_wake: bool) -> tuple[str, tuple[str, bool, str] | None]:
    """Resolve the preliminary route-projection pin and call-local Settings-slot provenance in one coherent reading."""
    account = reconcile_dispatch_pin(context, role, (str(model or ""), bool(use_local)), account, round_wake=round_wake)
    if getattr(account, "unsettled_provisional", False):
        check_active_forced_retry_after(role, model, bool(use_local), str(account), account=account)
        return account, (None if role in getattr(context, "overrides", {}) else getattr(account, "settings_binding", None))
    unresolved, revalidates = bool(getattr(account, "unresolved_hold", False)), _revalidates_verified(account, role)
    settings_wrapped = account is not None and getattr(account, "settings_binding", None) is not None
    if account is not None and not unresolved and not revalidates and not settings_wrapped:
        check_active_forced_retry_after(role, model, bool(use_local), str(account), account=account)
        origin = None if role in getattr(context, "overrides", {}) else getattr(account, "settings_binding", None)
        return str(account), origin
    from ouroboros.failure_classification import raise_following_moved
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, model_role_option
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.route_choice import ROUTE_MOVED_WAKE, _slot_role_binding, live_route_scope

    ignored = getattr(account, "ignored_slot", ())
    target_role = _exclusion_role(ignored, role)
    with live_route_scope():
        if unresolved:
            if revalidates and verified_retry_pin_stands(account, role):
                check_active_forced_retry_after(role, model, bool(use_local), account, account=account)
                origin = None if role in getattr(context, "overrides", {}) else getattr(account, "settings_binding", None)
                return account, origin
            if ignored and exclusion_stands(account, role):
                carry_excluded_pin(getattr(context, "tool_context", None), role, (str(model or ""), bool(use_local)), account, acting=is_acting_round_call(role, round_wake=round_wake))
                raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
            try:
                model_role_option(MODEL_ACCOUNTS_KEY, target_role, model=model, use_local=use_local)
            except Exception as error:
                raise_following_moved(error, getattr(context, "tool_context", None), role, round_wake=round_wake)
                raise
            if ignored:
                carry_excluded_pin(getattr(context, "tool_context", None), role, (str(model or ""), bool(use_local)), account, acting=is_acting_round_call(role, round_wake=round_wake))
            raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
        if revalidates:
            if verified_retry_pin_stands(account, role):
                check_active_forced_retry_after(role, model, bool(use_local), account, account=account)
                origin = None if role in getattr(context, "overrides", {}) else getattr(account, "settings_binding", None)
                return account, origin
            _raise_stale_verified_route(context, role, target_role, model, bool(use_local),
                                        current_pin=str(account), round_wake=round_wake, pin=account)
        elif settings_wrapped:
            if _checks_followed_route(context, role, round_wake=round_wake) and followed_route_moved(getattr(context, "tool_context", None), ignored_slot=ignored):
                if ignored:
                    carry_excluded_pin(getattr(context, "tool_context", None), role, (str(model or ""), bool(use_local)), account, acting=is_acting_round_call(role, round_wake=round_wake))
                raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
            if _helper_call_follows_settings(context, role, round_wake=round_wake):
                current = _slot_role_binding(role)
                if current and not _same_route_dest(current, (str(model or ""), bool(use_local))):
                    if _ignored_switch_stands(role, ignored):
                        origin = None if role in getattr(context, "overrides", {}) else getattr(account, "settings_binding", None)
                        return str(account), origin
                    error = ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                    error.helper_rebind = current
                    raise error
            check_active_forced_retry_after(role, model, bool(use_local), str(account), account=account)
            origin = None if role in getattr(context, "overrides", {}) else getattr(account, "settings_binding", None)
            return str(account), origin
        try:
            pin = model_role_option(MODEL_ACCOUNTS_KEY, target_role, model=model, use_local=use_local)
        except Exception as error:
            raise_following_moved(error, getattr(context, "tool_context", None), role, round_wake=round_wake)
            raise
        check_active_forced_retry_after(role, model, bool(use_local), str(pin or ""))
        origin = None
        if _helper_call_follows_settings(context, role, round_wake=round_wake):
            slot = _slot_role_binding(role)
            if slot and _same_route_dest(slot, (model, use_local)):
                origin = (model, use_local, str(pin or ""))
        return str(pin or ""), origin


def wait_pin_origin(waiter: Any, role: str, kwargs: dict, error: Any = None) -> tuple[str, bool, tuple | None]:
    """``(inherited_role, from_settings, settings_origin)`` for one waiting call, purely from call-local facts."""
    from ouroboros.model_slots import SAFETY_SLOT_WATCH
    from ouroboros.route_choice import _helper_role_follows_settings
    from ouroboros.supervisor_route import supervisor_binding

    given = kwargs.get("model_account_override")
    ctx = getattr(waiter, "tool_context", None)
    cognitive, sup_role = (supervisor_binding({"model_role": role, "task_metadata": getattr(ctx, "task_metadata", {})})
                           if ctx is not None else (None, ""))
    inherited = (cognitive or {}).get("follows_role") if role == sup_role and role not in waiter.overrides else ""
    safety_origin = (watch.binding if role == "safety" and _helper_role_follows_settings(waiter, role)
                     and (watch := SAFETY_SLOT_WATCH.get()) is not None else None)
    origin = None if role in waiter.overrides else (
        getattr(given, "settings_binding", None) or getattr(error, "_settings_binding", None) or safety_origin)
    from_settings = (given is None or bool(inherited)
                     or (origin is not None and _same_route_dest(origin, (kwargs["model"], bool(kwargs.get("use_local"))))
                         and str(origin[2]) == str(given)))
    return inherited, from_settings, origin


def align_wait_watch_entry(watch_state: dict, role: str, watched_role: str, binding: tuple,
                           origin: tuple | None = None) -> None:
    """Align a Settings-derived wait baseline to the refused attempt's binding without clobbering another role's watch."""
    from ouroboros.model_slots import SAFETY_SLOT_WATCH

    if (entry := watch_state.get("slot_entry")) and entry[0] == watched_role:
        same_route = bool(entry[1]) and _same_route_dest(entry[1], binding)
        recorded = (not watch_state.get("round_wake") and not (role == "safety" and SAFETY_SLOT_WATCH.get() is not None)
                    and origin is not None and _same_route_dest(origin, binding))
        if (recorded or same_route) and not same_route_binding(entry[1], binding):
            watch_state["slot_entry"] = (entry[0], binding)


def read_canonical_rows(waiter: Any) -> tuple[dict, bool]:
    """Read all wait rows from the canonical store; return ``({}, True)`` on transient ``StoreBusy`` contention."""
    read_rows = getattr(waiter, "read_rows", None)
    if not callable(read_rows):
        return {}, False
    try:
        return (read_rows() or {}), False
    except Exception as exc:
        from ouroboros.store import StoreBusy
        if isinstance(exc, StoreBusy):
            return {}, True
        raise


def _read_canonical_row(waiter: Any, wait_id: str) -> tuple[dict, bool]:
    """Read ``wait_id`` from the canonical store; return ``({}, True)`` on transient ``StoreBusy`` contention."""
    rows, busy = read_canonical_rows(waiter)
    return ({} if busy else (rows.get(wait_id) or {})), busy


def _main_save_slot_from_row(row: dict) -> tuple:
    """Exact Main rollback/in-flight binding recorded on ``row``, or ``()`` if no Main save marker is set."""
    if not row or not row.get("_main_settings_save_request_id"):
        return ()
    binding = row.get("_main_settings_save_binding")
    if isinstance(binding, (list, tuple)) and len(binding) == 3:
        return ("main", str(binding[0] or ""), bool(binding[1]), str(binding[2] or ""))
    from ouroboros.route_choice import _slot_role_binding
    return ("main", *_slot_role_binding("main"))


def main_save_slot(role: str, row: dict) -> tuple:
    """Return ``row``'s Main rollback/in-flight slot binding when ``role == 'main'``, else ``()``."""
    return _main_save_slot_from_row(row) if role == "main" else ()


def main_save_stands(role: str, watched_role: str, row: dict) -> bool:
    """Whether ``row``'s Main save marker still stands as the live value of ``watched_role`` in Settings."""
    if role != "main" or not row.get("_main_settings_save_request_id"):
        return False
    from ouroboros.route_choice import live_route_scope

    with live_route_scope():
        return _ignored_switch_stands(watched_role, _main_save_slot_from_row(row))


def verified_retry_pin_stands(pin: Any, role: str) -> bool:
    """Whether ``pin`` carries a one-shot ``verified_retry`` whose ignored unapplied switch(es) still stand in Settings."""
    if not getattr(pin, "verified_retry", False):
        return False
    return not getattr(pin, "ignored_slot", ()) or exclusion_stands(pin, role)


def verified_retry_stands(resumed: Any, role: str) -> bool:
    """Whether ``resumed`` carries a one-shot ``verified_retry`` whose ignored unapplied switch still stands."""
    return verified_retry_pin_stands((resumed or {}).get("model_account_override"), role)


def refresh_retry_kwargs(waiter: Any, role: str, kwargs: dict) -> dict:
    """Revalidate a Settings-derived ``verified_retry`` or helper Settings pin in one coherent Settings reading."""
    pin = kwargs.get("model_account_override")
    is_verified = bool(getattr(pin, "verified_retry", False))
    settings_wrapped = pin is not None and getattr(pin, "settings_binding", None) is not None
    if not is_verified and not settings_wrapped:
        return kwargs
    from ouroboros.model_slots import apply_wait_rebind, kept_route_binding
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.route_choice import ROUTE_MOVED_WAKE, _slot_role_binding, live_route_scope

    ignored = getattr(pin, "ignored_slot", ())
    watched_role = _exclusion_role(ignored, role)
    model, local = kwargs["model"], bool(kwargs.get("use_local"))
    with live_route_scope():
        if not is_verified:
            if _helper_call_follows_settings(waiter, role):
                current = _slot_role_binding(role)
                if current and not _same_route_dest(current, (model, local)) and not _ignored_switch_stands(role, ignored):
                    return apply_wait_rebind(kwargs, current)
            return kwargs
        if verified_retry_pin_stands(pin, role):
            return kwargs
        if not _revalidates_verified(pin, role):
            return {**kwargs, "model_account_override": str(pin)}
        if watched_role.startswith("fallback:") or (_checks_followed_route(waiter, role) and followed_route_moved(getattr(waiter, "tool_context", None), ignored_slot=ignored)):
            if ignored:
                carry_excluded_pin(getattr(waiter, "tool_context", None), role, (model, local), pin, acting=is_acting_round_call(role))
            raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
        if watched_role == role and _helper_call_follows_settings(waiter, role):
            current = _slot_role_binding(role)
            if current and not _same_route_dest(current, (model, local)):
                return apply_wait_rebind(kwargs, current)
        restore_none = bool(getattr(pin, "restore_none", False))
        live = kept_route_binding(model, local, watched_role)[2:]
        if live:
            return {**kwargs, "model_account_override": settings_pin(
                live[0], (model, local, live[0]), restore_none=restore_none, ignored_slot=ignored)}
        return kwargs


def poll_wait_control(waiter: Any, role: str, error: Exception, owner_model_wake: bool,
                      callback: Any) -> tuple[str | None, bool]:
    """Read wait control/pause/wake authorities; return ``(None, True)`` on transient ``StoreBusy`` contention."""
    from ouroboros.owner_model import waiting_wake
    from ouroboros.store import StoreBusy

    drain_owed_custody()
    try:
        control = (waiter.control_reason() or waiter.pre_dispatch_pause()
                   or (waiting_wake(waiter) if owner_model_wake else None) or (callback() if callback else None))
    except StoreBusy:
        return None, True
    return (str(control) if control else None), False


def _main_save_ignored_slot(waiter: Any, wait_id: str) -> tuple[tuple, bool]:
    """Exact binding of an in-flight or rolled-back Main save marker on ``wait_id``, plus ``busy`` flag."""
    row, busy = _read_canonical_row(waiter, wait_id)
    if busy:
        return (), True
    if not row or not waiter._owns_wait(row) or row.get("state") != "waiting":
        return (), False
    return _main_save_slot_from_row(row), False


def reconcile_exclusion(role: str, row: dict, ignored_slot: tuple) -> tuple:
    """Merge a closing wait's atomic prior snapshot and Main save marker with prior exclusions without losing any."""
    return merge_exclusions(_row_unapplied_exclusion(role, row.pop("_resolved_prior", None)), main_save_slot(role, row), ignored_slot)


def carry_wait_exclusion(waiter: Any, role: str, from_settings: bool, kwargs: dict,
                         account_intent: str, excluded: tuple, *, round_wake: bool | None = None) -> None:
    """Preserve a waiting call's standing exclusion onto ``tool_context`` across a passive ``ROUTE_MOVED_WAKE``."""
    ctx = getattr(waiter, "tool_context", None)
    if not (from_settings and excluded and ctx is not None):
        return
    pin = verified_retry_kwargs(kwargs, account_intent, True, from_settings=True, ignored_slot=excluded)["model_account_override"]
    carry_excluded_pin(ctx, role, (kwargs["model"], bool(kwargs.get("use_local"))), pin, acting=is_acting_round_call(role, round_wake=round_wake))


def finish_wait_retry(waiter: Any, role: str, from_settings: bool, kwargs: dict, admitted_pin: str,
                      keep_v: bool, excluded: tuple, slot_followed: bool, *, round_wake: bool | None = None) -> dict:
    """Build retry kwargs on wait completion and record any standing exclusion on ``tool_context`` for recovery."""
    filtered = _filter_self_exclusion(role, (kwargs["model"], bool(kwargs.get("use_local"))), admitted_pin, excluded)
    out = verified_retry_kwargs(kwargs, admitted_pin, keep_v if (not excluded or filtered) else False,
                                from_settings=from_settings, ignored_slot=filtered, slot_followed=slot_followed)
    if from_settings and filtered and (ctx := getattr(waiter, "tool_context", None)) is not None:
        carry_excluded_pin(ctx, role, (out["model"], bool(out.get("use_local"))), out.get("model_account_override"), acting=is_acting_round_call(role, round_wake=round_wake))
    return out


def finish_chat_route(context: Any, values: dict, route: dict | None, usage: dict) -> None:
    """Reconcile a completed call's route pin; retire only helper-slot exclusions here (rounds retire on accepted reply)."""
    drain_owed_custody()
    usage["model_role_route"], _ = reconcile_route_pin(route, None, usage=usage)
    from ouroboros.route_choice import _HELPER_SLOT_ROLES
    role = str(values.get("model_role") or "")
    if not is_acting_round_call(role) and (role in _HELPER_SLOT_ROLES or role == "heavy"):
        clear_carried_excluded_pin(getattr(context, "tool_context", None), role, helper=True)


def _effective_ignored_slot(waiter: Any, wait_id: str, role: str, ignored_slot: tuple) -> tuple[tuple, bool]:
    """Union of THIS wait's own unapplied switch (unconfirmed, armed receipt-rollback, or Main rollback) and prior exclusions."""
    row, busy = _read_canonical_row(waiter, wait_id)
    if busy:
        return (), True
    current = ()
    if row and waiter._owns_wait(row) and row.get("state") == "waiting":
        owed = row.get("pending_action")
        if _switch_may_be_saved(row, owed):
            current = _switch_slot_from_row(role, row, owed)
        if role == "main":
            current = merge_exclusions(current, _main_save_slot_from_row(row))
    return merge_exclusions(current, ignored_slot), False


def wait_poll_pin(watched_role: str, from_settings: bool, model: str, use_local: bool,
                  given: Optional[str], account_intent: str, ignored_slot: tuple = ()) -> tuple:
    """The effective account tuple to poll/confirm, ignoring an unconfirmed saved switch on ``watched_role``."""
    if not from_settings:
        return (given,)
    from ouroboros.model_slots import kept_route_binding
    from ouroboros.route_choice import live_route_scope

    with live_route_scope():
        if _ignored_switch_stands(watched_role, ignored_slot):
            return (account_intent,)
        return kept_route_binding(model, use_local, watched_role)[2:]


def publish_unless_busy(publish_fn: Any, *args: Any, **kwargs: Any) -> tuple[Any, bool]:
    """Run ``publish_fn``; return ``(None, True)`` on transient ``StoreBusy`` so wait loops defer cleanly."""
    try:
        return publish_fn(*args, **kwargs), False
    except Exception as exc:
        from ouroboros.store import StoreBusy
        if isinstance(exc, StoreBusy):
            return None, True
        raise


def apply_wait_action(waiter: Any, row: dict, role: str, watched_role: str,
                      from_settings: bool, kwargs: dict, account_intent: str,
                      ignored_slot: tuple, error: Exception, *, slot_followed: bool = False) -> tuple[str, dict | None, bool]:
    """Pop and commit an accepted Switch or Retry action; re-queue on transient ``StoreBusy`` without ending the wait."""
    from ouroboros.model_slots import apply_wait_rebind
    from ouroboros.model_wait import ModelWaitInterrupted

    with waiter.lock:
        action = row.pop("_action", None)
    if not action:
        return "", None, False
    switched = action["action"] == "switch"
    applied = "model_switched" if switched else "retry_requested"
    current, busy = publish_unless_busy(waiter._publish, row, resolution=applied, applied_request_id=action["request_id"])
    if busy:
        with waiter.lock:
            row.setdefault("_action", action)
        return "", None, True
    if current is not None:
        if waiter._owns_wait(current) and current.get("state") == "waiting":
            return "", None, False  # the accepted recipient ceased to stand before the switch took effect
        raise ModelWaitInterrupted("task_ended", role=role, cause=error)
    if switched:
        clear_carried_excluded_pin(getattr(waiter, "tool_context", None), role, helper=not is_acting_round_call(role))
        model, local, account = selected = action["model"], action["use_local"], action["credential_profile_id"]
        waiter.overrides[role] = {"model": model, "use_local": local, "model_account_override": account}
        waiter.recipients[role] = dict(action.get("recipient") or {})  # remote_recipients.admit_send
        return applied, apply_wait_rebind(kwargs, selected, explicit=True), False
    return applied, manual_retry_kwargs(waiter, role, watched_role, from_settings, kwargs, account_intent, ignored_slot, row, slot_followed=slot_followed), False


def verified_retry_kwargs(kwargs: dict, admitted_pin: str, keep_verified: bool, *,
                          from_settings: bool = True, ignored_slot: tuple = (),
                          slot_followed: bool = False) -> dict:
    """Carry ``admitted_pin`` for one authorized retry when an unapplied switch stood, preserving Settings provenance
    and exclusions independently of the one-shot ``verified_retry`` flag."""
    prev = kwargs.get("model_account_override")
    restore_none = from_settings and (prev is None or bool(getattr(prev, "restore_none", False)))
    if keep_verified:
        binding = (kwargs["model"], bool(kwargs.get("use_local")), admitted_pin) if from_settings else None
        return {**kwargs, "model_account_override": settings_pin(
            admitted_pin, binding, verified_retry=True, restore_none=restore_none, ignored_slot=ignored_slot)}
    if not from_settings:
        return {**kwargs, "model_account_override": str(prev)} if getattr(prev, "verified_retry", False) else kwargs
    if restore_none:
        if slot_followed or ignored_slot:
            return {**kwargs, "model_account_override": settings_pin(
                admitted_pin, (kwargs["model"], bool(kwargs.get("use_local")), admitted_pin),
                restore_none=True, ignored_slot=ignored_slot)}
        return {**kwargs, "model_account_override": None} if prev is not None else kwargs
    if getattr(prev, "verified_retry", False) or getattr(prev, "settings_binding", None) is not None or ignored_slot:
        return {**kwargs, "model_account_override": settings_pin(
            admitted_pin, (kwargs["model"], bool(kwargs.get("use_local")), admitted_pin), ignored_slot=ignored_slot)}
    return kwargs


def manual_retry_kwargs(waiter: Any, role: str, watched_role: str, from_settings: bool, kwargs: dict,
                        account_intent: str, ignored_slot: tuple, row: dict, *, slot_followed: bool = False) -> dict:
    """Resolve ``model_account_override`` for an accepted manual Retry: keep fixed pins, honor any standing unapplied
    switch/Main rollback guard, rebind moved Settings-following helpers, and carry exclusions across reprepare."""
    prev = kwargs.get("model_account_override")
    if not from_settings:
        return {**kwargs, "model_account_override": str(prev)} if getattr(prev, "verified_retry", False) else kwargs
    from ouroboros.model_slots import apply_wait_rebind, kept_route_binding
    from ouroboros.route_choice import _slot_role_binding, live_route_scope

    with live_route_scope():
        main_slot = (_main_save_slot_from_row(row) or (_main_save_ignored_slot(waiter, str(row.get("wait_id") or ""))[0] if row.get("wait_id") else ())) if role == "main" else ()
        reconciled = merge_exclusions(main_slot, ignored_slot)
        if _ignored_switch_stands(watched_role, reconciled):
            return finish_wait_retry(waiter, role, True, kwargs, account_intent, True, reconciled, False)
        helper_follows = watched_role == role and slot_followed
        if helper_follows:
            current = _slot_role_binding(role)
            if current and not _same_route_dest(current, (kwargs["model"], bool(kwargs.get("use_local")))):
                out = apply_wait_rebind(kwargs, current, ignored_slot=reconciled)
                if reconciled:
                    carry_excluded_pin(getattr(waiter, "tool_context", None), role, (out["model"], bool(out.get("use_local"))), out.get("model_account_override"), acting=is_acting_round_call(role))
                return out
        restore_none = prev is None or bool(getattr(prev, "restore_none", False))
        live = kept_route_binding(kwargs["model"], bool(kwargs.get("use_local")), watched_role)[2:]
        if reconciled:
            chosen = live[0] if live else account_intent
            return finish_wait_retry(waiter, role, True, kwargs, chosen, True, reconciled, False)
        if restore_none:
            if helper_follows and live:
                return {**kwargs, "model_account_override": settings_pin(
                    live[0], (kwargs["model"], bool(kwargs.get("use_local")), live[0]), restore_none=True)}
            return {**kwargs, "model_account_override": None} if prev is not None else kwargs
        if live:
            return {**kwargs, "model_account_override": settings_pin(
                live[0], (kwargs["model"], bool(kwargs.get("use_local")), live[0]), restore_none=restore_none)}
        if watched_role == role:
            return {**kwargs, "model_account_override": None}
        return verified_retry_kwargs(kwargs, account_intent, False, from_settings=True)


def unconfirmed_switch_state(waiter: Any, wait_id: str, role: str, unconfirmed: dict, ignored_slot: tuple,
                             current: Optional[dict] = None) -> tuple[dict, tuple, bool]:
    """Detect an unconfirmed saved wait-card switch from the canonical row and union it into ``ignored_slot``."""
    row = current
    if row is None:
        row, busy = _read_canonical_row(waiter, wait_id)
        if busy:
            return unconfirmed, ignored_slot, True
        if not row or not waiter._owns_wait(row) or row.get("state") != "waiting":
            return unconfirmed, ignored_slot, False
    owed = row.get("pending_action")
    if (not isinstance(owed, dict) or row.get("_mail_write_unconfirmed") != owed.get("request_id") or owed == unconfirmed):
        return unconfirmed, ignored_slot, False
    if current is None and not (owed.get("action") == "switch" and row.get("saved_request_id") == owed.get("request_id")):
        return unconfirmed, ignored_slot, False
    if owed.get("action") == "switch" and row.get("saved_request_id") == owed.get("request_id"):
        from ouroboros.model_slots import saved_model_role_binding
        new_slot = (role, *saved_model_role_binding(
            role, owed["model"], owed["use_local"], owed["credential_profile_id"]),
            tuple(row.get("_saved_fallback_connection") or ()) or None)
        ignored_slot = merge_exclusions(new_slot, ignored_slot)
    return owed, ignored_slot, False


def select_poll_pin(waiter: Any, wait_id: str, role: str, watched_role: str, from_settings: bool,
                    model: str, use_local: bool, given: Optional[str], account_intent: str,
                    unconfirmed: dict, ignored_slot: tuple) -> tuple[dict, tuple, tuple]:
    """Coordinate the Settings snapshot and canonical wait row so an unapplied save racing between them never polls B."""
    from ouroboros.route_choice import live_route_scope, route_settings_view

    unconfirmed, ignored_slot, busy = unconfirmed_switch_state(waiter, wait_id, role, unconfirmed, ignored_slot)
    if busy:
        return unconfirmed, ignored_slot, ()
    for _ in range(2):
        with live_route_scope():
            route_settings_view()
            effective, busy = _effective_ignored_slot(waiter, wait_id, role, ignored_slot)
            if busy:
                return unconfirmed, ignored_slot, ()
            live = wait_poll_pin(watched_role, from_settings, model, use_local, given, account_intent, effective)
            next_unconfirmed, next_ignored, busy1 = unconfirmed_switch_state(waiter, wait_id, role, unconfirmed, ignored_slot)
            next_effective, busy2 = _effective_ignored_slot(waiter, wait_id, role, next_ignored)
            if busy1 or busy2:
                return unconfirmed, ignored_slot, ()
            if next_unconfirmed == unconfirmed and next_ignored == ignored_slot and next_effective == effective:
                return unconfirmed, ignored_slot, live
            unconfirmed, ignored_slot = next_unconfirmed, next_ignored
            live = wait_poll_pin(watched_role, from_settings, model, use_local, given, account_intent, next_effective)
    return unconfirmed, ignored_slot, live


def _fallback_entry_changed(watch_state: dict, ignored_slot: tuple) -> bool:
    if (fb_entry := watch_state.get("fallback_entry")) is None:
        return False
    from ouroboros.route_choice import _fallback_watch_state

    slots = exclusion_slots(ignored_slot)
    current_fb = _fallback_watch_state()
    return len(current_fb) != len(fb_entry) or any(
        (not same_route_binding(now[0], old[0]) or now[1] != old[1])
        and not any(
            not same_route_binding(now[0], old[0]) and item[0] == f"fallback:{i}" and same_route_binding(now[0], item[1:4])
            and (len(item) == 4 or (len(item) == 5 and (now[1] == item[4] or (now[1] is not None and item[4] == ("", now[1][1])))))
            for item in slots)
        for i, (now, old) in enumerate(zip(current_fb, fb_entry)))


def wait_watch_with_save_guard(waiter: Any, wait_id: str, role: str, watch_state: dict, *,
                               ignored_slot: tuple = ()) -> tuple[str, Any]:
    """Run ``wait_watch_change`` without pinning an outer Settings snapshot; guard rollback saves cleanly."""
    from ouroboros.route_choice import ROUTE_MOVED_WAKE, wait_watch_change

    effective, busy = watch_guard_slot(waiter, wait_id, role, ignored_slot)
    if busy:
        return "", None
    passive, rebind = wait_watch_change(waiter, watch_state, ignored_slot=effective)
    if passive == ROUTE_MOVED_WAKE:
        reconciled, busy = watch_guard_slot(waiter, wait_id, role, ignored_slot)
        if busy:
            return "", None
        if reconciled != effective:
            return wait_watch_change(waiter, watch_state, ignored_slot=reconciled)
    return passive, rebind


def confirm_catalog_retry(waiter: Any, wait_id: str, role: str, watch_state: dict, watched_role: str,
                          from_settings: bool, model: str, use_local: bool, live_pin: str, *,
                          account_intent: str = "", unconfirmed: dict | None = None,
                          ignored_slot: tuple = ()) -> tuple[str, Any, dict, tuple, bool]:
    """Reconcile canonical switch state and revalidate slot/fallback watches after catalog admission."""
    from ouroboros.model_slots import kept_route_binding
    from ouroboros.route_choice import (
        ROUTE_MOVED_WAKE, _helper_role_follows_settings, _slot_role_binding,
        following_moved, follows, live_route_scope, route_settings_view,
    )

    unconfirmed = {} if unconfirmed is None else unconfirmed
    for attempt in range(2):
        with live_route_scope():
            route_settings_view()
            next_unconfirmed, next_ignored, busy1 = unconfirmed_switch_state(waiter, wait_id, role, unconfirmed, ignored_slot)
            if busy1:
                return "", None, unconfirmed, ignored_slot, False
            changed = next_unconfirmed != unconfirmed or next_ignored != ignored_slot
            unconfirmed, ignored_slot = next_unconfirmed, next_ignored
            if changed and attempt == 0:
                continue  # restart with a fresh Settings snapshot matching the new unconfirmed claim
            effective, busy2 = _effective_ignored_slot(waiter, wait_id, role, ignored_slot)
            if busy2:
                return "", None, unconfirmed, ignored_slot, False
            own_slot_watched = False
            if (slot_entry := watch_state.get("slot_entry")) is not None:
                slot_role, entry_binding = slot_entry
                round_wake, ctx = watch_state.get("round_wake"), getattr(waiter, "tool_context", None)
                eligible = (follows(getattr(ctx, "route_choice", None)) == slot_role if round_wake
                            else _helper_role_follows_settings(waiter, slot_role))
                if eligible:
                    own_slot_watched = slot_role == watched_role and same_route_binding(entry_binding, (model, bool(use_local), live_pin))
                    current = _slot_role_binding(slot_role)
                    if not slot_is_excluded(slot_role, current, effective) and (current or round_wake) and (
                            not same_route_binding(current, entry_binding) or (round_wake and following_moved(ctx, current[:2]))):
                        return ROUTE_MOVED_WAKE, (None if round_wake else current), unconfirmed, ignored_slot, False
            if _fallback_entry_changed(watch_state, effective):
                return ROUTE_MOVED_WAKE, None, unconfirmed, ignored_slot, False
            unapplied = _ignored_switch_stands(watched_role, effective)
            kept_ignored = ignored_slot
            if not (from_settings or own_slot_watched):
                return "resource_available", None, unconfirmed, kept_ignored, unapplied
            now_pin = (account_intent,) if unapplied else kept_route_binding(model, use_local, watched_role)[2:]
            return ("resource_available", None, unconfirmed, kept_ignored, unapplied) if now_pin == (live_pin,) else ("", None, unconfirmed, ignored_slot, False)
    return "", None, unconfirmed, ignored_slot, False


def deferred_retry_account(task: dict, context_fit_plan: Any, waiter: Any, resumed: dict,
                           slot: Any, llm: Any, model: str, local: bool, role: str, recovery: Any) -> Optional[str]:
    """Resolve the deferred retry's checked account in one Settings snapshot, preserving exclusions and provenance."""
    from ouroboros.failure_classification import unheld_account
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.model_slots import prepared_model_binding, task_model_binding
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.route_choice import ROUTE_MOVED_WAKE, live_route_scope
    from ouroboros.supervisor_route import supervisor_binding

    overridden = role in (getattr(waiter, "overrides", None) or {})
    cognitive, sup_role = supervisor_binding(task)
    inherited = bool(not overridden and role == sup_role and (cognitive or {}).get("follows_role"))
    with live_route_scope():
        resumed_pin = resumed.get("model_account_override")
        is_verified = bool(getattr(resumed_pin, "verified_retry", False))
        resumed_ignored = getattr(resumed_pin, "ignored_slot", ())
        excluded_now = getattr(resumed_pin, "settings_binding", None) is not None and exclusion_stands(resumed_pin, role)
        if inherited and (is_verified or excluded_now):
            if verified_retry_stands(resumed, role) or excluded_now:
                account = resumed_pin
            elif followed_route_moved(slot, llm, ignored_slot=resumed_ignored):
                if resumed_ignored:
                    carry_excluded_pin(slot, role, (model, local), resumed_pin)
                raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
            else:
                try:
                    _, account = task_model_binding(task, context_fit_plan=context_fit_plan,
                                                    overrides=waiter.overrides, send_route=(model, local))
                except ConnectionUnavailable:
                    return resumed_pin
        else:
            _, account = prepared_model_binding(task, context_fit_plan=context_fit_plan,
                                                overrides=waiter.overrides, send_route=(model, local))
            if account is None and (is_verified or excluded_now):
                if verified_retry_stands(resumed, role) or excluded_now:
                    account = resumed_pin
                elif role.startswith("fallback:") or followed_route_moved(slot, llm, ignored_slot=resumed_ignored):
                    if resumed_ignored:
                        carry_excluded_pin(slot, role, (model, local), resumed_pin)
                    raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
        checked_pin = unheld_account(slot, role, (model, local), account, recovery, carry_pin=resumed_pin)
        if account is not resumed_pin and (account is None or inherited) and (is_verified or resumed_ignored):
            if checked_pin is None:
                return resumed_pin
            if getattr(resumed_pin, "settings_binding", None) is not None:
                out_pin = settings_pin(checked_pin, (model, bool(local), checked_pin),
                                       restore_none=bool(getattr(resumed_pin, "restore_none", False)),
                                       ignored_slot=resumed_ignored)
                if resumed_ignored:
                    carry_excluded_pin(slot, role, (model, local), out_pin)
                return out_pin
        return checked_pin


def followed_route_moved(ctx: Any, llm: Any = None, *, fallback_route: tuple[str, bool] | None = None,
                         ignored_slot: tuple = ()) -> bool:
    """Whether ``ctx``'s followed role moved from its acting/bound route, ignoring excluded unapplied switches."""
    from ouroboros.route_choice import following_moved, following_route, follows

    if not (followed := follows(getattr(ctx, "route_choice", None))):
        return False
    if ignored_slot and _ignored_switch_stands(followed, ignored_slot):
        return False
    current = following_route(followed, llm if callable(getattr(llm, "default_model", None)) else None)
    return (following_moved(ctx, current)
            or (fallback_route is not None and not getattr(ctx, "active_model", "")
                and not getattr(ctx, "_route_binding", None) and not _same_route_dest(current, fallback_route)))


def continuation_probe_binding(ctx: Any, model: str, use_local: bool, llm: Any = None) -> tuple:
    """Coherent live binding for lost-answer recovery: ``()`` if the followed role moved (model, locality, or pin)."""
    from ouroboros import failure_classification, loop_transport
    from ouroboros.route_choice import live_route_scope

    with live_route_scope():
        if followed_route_moved(ctx, llm, fallback_route=(str(model or ""), bool(use_local)),
                                ignored_slot=carried_ignored_slot(ctx)):
            return ()
        return failure_classification.live_retry_binding(loop_transport._acting_binding(ctx, model, use_local=use_local))
