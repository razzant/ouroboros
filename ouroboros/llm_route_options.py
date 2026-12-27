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
def with_work_route_options(route_options: Optional[Mapping[str, Any]], *, route: str = "", by: str = "mind", runtime_mode: str = ""):
    """Bind work-local or per-child OpenRouter ``route_options`` (and optional authority/mode) for ``route``."""
    bound_opts = copy.deepcopy(dict(route_options)) if route_options is not None else None
    token = _WORK_ROUTE_OPTIONS.set((str(route or "").strip(), bound_opts, str(by or "mind").strip(), str(runtime_mode or "").strip()))
    try: yield
    finally: _WORK_ROUTE_OPTIONS.reset(token)
def current_work_route_binding(route: str = "") -> Tuple[Optional[Dict[str, Any]], str, str]:
    """Return ``(options_or_None, by, runtime_mode)`` matching ``route`` (empty route matches unbound work)."""
    bound = _WORK_ROUTE_OPTIONS.get()
    if not isinstance(bound, tuple) or len(bound) < 2: return None, "mind", ""
    bound_route, opts = bound[0], bound[1]
    by, rt_mode = str(bound[2] if len(bound) >= 3 else "mind") or "mind", str(bound[3] if len(bound) >= 4 else "") or ""
    if opts is None: return None, by, rt_mode
    if not bound_route: return copy.deepcopy(opts), by, rt_mode
    from ouroboros.serving_preferences import canonical_route_key
    return (copy.deepcopy(opts), by, rt_mode) if canonical_route_key(bound_route) == canonical_route_key(route) else (None, "mind", rt_mode)
def current_work_route_options(route: str = "") -> Optional[Dict[str, Any]]:
    """Return active work-local ``route_options`` matching ``route``, or ``None``."""
    return current_work_route_binding(route)[0]
def openrouter_host_pins(model: str, messages: Optional[list] = None) -> Dict[str, Any]:
    """Protocol-level host pins for an OpenRouter call (shared by pre-checks and send dispatch)."""
    from ouroboros.reasoning_artifacts import sealed_reasoning_is_portable, transcript_has_sealed_reasoning
    norm = str(model or "").strip().lstrip("~")
    if "::" in norm: norm = norm.split("::", 1)[1].strip().lstrip("~")
    pins: Dict[str, Any] = {"require_parameters": True} if norm.startswith("anthropic/") else {}
    if not sealed_reasoning_is_portable(norm) if messages is None else transcript_has_sealed_reasoning(messages, norm): pins["allow_fallbacks"] = False
    return pins

ROUTING_RULE_SHAPE = f"must be a preset ({', '.join(_OR_PROVIDER_PRESETS)}), a JSON object, or off for no rule."
def routing_rule(raw: Any) -> Optional[Dict[str, Any]]:
    """One routing value: a preset name, raw JSON object text, or an object (copied); ``{}`` where none is given or a word
    says so, None for one nobody can use (a brace lost, a preset misspelled, a host's bare name)."""
    if isinstance(raw, dict): return copy.deepcopy(raw)
    if not isinstance(raw, (str, type(None))): return None
    raw = (raw or "").strip()
    if raw.lower() in {"", "0", "false", "no", "off", "none", "null"}: return {}
    if (preset := _OR_PROVIDER_PRESETS.get(raw.lower())) is not None: return dict(preset)
    try: parsed = json.loads(raw)
    except (ValueError, TypeError): return None
    return parsed if isinstance(parsed, dict) else None
def _or_provider_value(raw: Any) -> Dict[str, Any]:
    """``routing_rule`` for whoever only describes a route; a request under an unusable one does not leave."""
    return routing_rule(raw) or {}
def unusable_owner_rule(connection_routing: Any = None) -> str:
    """Why what this rule governs (chat, web search, video) does not leave for OpenRouter while ``OUROBOROS_OR_PROVIDER``,
    or the connection's own rule, holds what nobody can use, "" otherwise."""
    where = ("provider_routing of this connection" if routing_rule(connection_routing) is None else
             "OUROBOROS_OR_PROVIDER" if routing_rule(runtime_setting("OUROBOROS_OR_PROVIDER")) is None else "")
    return where and (f"The provider rule in {where} can't be read, and it may limit who receives your messages, so no "
                      f"conversation, web search or video is sent to OpenRouter under it. It {ROUTING_RULE_SHAPE} Correct it "
                      "in settings.json, or where Ouroboros is launched.")
def _resolve_or_provider(connection_routing: Any = None) -> Dict[str, Any]:
    """Resolve ``OUROBOROS_OR_PROVIDER`` merged with a connection's own ``provider_routing``; empty/unset/unusable -> ``{}``."""
    return {**_or_provider_value(runtime_setting("OUROBOROS_OR_PROVIDER")), **_or_provider_value(connection_routing)}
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
    _HELPER_CALL_KEYS, _SettingsBindingPin as _SettingsBindingPin, _carried_key, _carried_table, _effective_followed_role,
    _exclusion_key, _exclusion_role, _filter_invalidated_exclusions, _filter_self_exclusion, _fitted_plan_pin,
    _ignored_switch_stands, _override_matches, _pin_retry_after_held, _plan_is_unverified, _plan_pin_matches, _reconcile_lock,
    _reconcile_staged_unsettled, _record_pruned_exclusions, _record_recovery_scope, _rewrap_pin, _row_unapplied_exclusion,
    _same_route_dest, _slots_differ, _switch_may_be_saved, _switch_slot_from_row, _tag_slot, adopted_fallback_pin,
    carried_excluded_pin as carried_excluded_pin, carried_fallback_route as carried_fallback_route, carried_ignored_slot,
    carried_wait_exclusions, carry_excluded_pin, check_active_forced_retry_after, clear_carried_excluded_pin,
    drain_owed_custody, exclusion_slots, exclusion_stands, fallback_slot_binding, guard_provisional_plan, helper_call_scope as helper_call_scope,
    is_acting_forced_call, is_acting_round_call, is_adopted_fallback, live_slot_unusable, merge_exclusions, pin_is_excluded,
    publish_wait_entry as publish_wait_entry, reconcile_dispatch_pin, remember_adopted_fallback_pin,
    resolve_wait_exit as resolve_wait_exit, same_route_binding, settings_pin, slot_is_excluded,
    stage_passive_exit as stage_passive_exit, standing_carried_pin as standing_carried_pin, task_binding_or_fallback,
    watch_guard_slot,
)
def slot_foreign_account(role: str, model: str, use_local: bool, *, any_dest: bool = False) -> bool:
    """Whether ``role``'s slot points to another destination whose account ``model_role_option`` would not reject."""
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, MODEL_ROLE_SETTINGS, _authored_role_option_with_owner, _configured_option_route
    if not role.startswith("fallback:") and (role not in MODEL_ROLE_SETTINGS or role == "fallback"): return False
    from ouroboros.provider_models import parse_model_route, subscription_binding_mismatch
    authored, owner = _authored_role_option_with_owner(MODEL_ACCOUNTS_KEY, role)
    cfg_model, cfg_local = _configured_option_route(owner, None)
    if (not role.startswith("fallback:") and not cfg_model and not cfg_local) or _same_route_dest((cfg_model, cfg_local), (str(model or ""), bool(use_local))): return False
    return any_dest or not authored or not subscription_binding_mismatch(
        parse_model_route(str(model or ""), use_local=bool(use_local)), parse_model_route(cfg_model, use_local=cfg_local))
def _fallback_row_excluded(watched_role: str, row: tuple, ignored_slot: tuple) -> bool:
    binding, now_conn = row
    return any(item[0] == watched_role and same_route_binding(binding, item[1:4])
               and (len(item) < 5 or now_conn == item[4] or (now_conn is not None and item[4] == ("", now_conn[1])))
               for item in exclusion_slots(ignored_slot))
def _invalidated_fallback_exclusion(watched_role: str, row: tuple | None, ignored_slot: tuple) -> bool:
    return bool(row and ignored_slot and slot_is_excluded(watched_role, row[0], ignored_slot) and not _fallback_row_excluded(watched_role, row, ignored_slot))
def _drop_invalidated_fallback_exclusions(watched_role: str, row: tuple | None, ignored_slot: tuple) -> tuple:
    if not (row and ignored_slot): return ignored_slot
    binding, now_conn = row
    return merge_exclusions(*(item for item in exclusion_slots(ignored_slot) if not (
        item[0] == watched_role and same_route_binding(binding, item[1:4]) and len(item) >= 5
        and now_conn != item[4] and not (now_conn is not None and item[4] == ("", now_conn[1])))))
def _fallback_watch_row(watched_role: str, rows: Any = None) -> tuple | None:
    if not (idx_s := watched_role.partition(":")[2]).isdigit(): return None
    if rows is None:
        from ouroboros.route_choice import _fallback_watch_state
        rows = _fallback_watch_state()
    return rows[int(idx_s)] if int(idx_s) < len(rows) else None
def _prune_carried_fallback_exclusions(ctx: Any, role: str, watched_role: str, row: tuple | None, *, acting: bool) -> None:
    if ctx is None or row is None: return
    table, ex_map, kgen, smeta = _carried_table(ctx, reconcile=False), getattr(ctx, "_carried_role_exclusions", None), (getattr(ctx, "_carried_key_gen", None) or {}), (getattr(ctx, "_helper_slot_meta", None) or {})
    hp, dropped = _carried_key(role, helper=True), []
    for k in ([k for k in (role, f"trial:{role}") if k in table] if acting else [k for k in table if k == hp or str(k).startswith(f"{hp}|")]):
        e_route, e_pin = table[k]
        if (new_ig := _drop_invalidated_fallback_exclusions(watched_role, row, old_ig := getattr(e_pin, "ignored_slot", ()))) != old_ig:
            new_keys = {(_exclusion_key(s), getattr(s, "wait_key", None)) for s in exclusion_slots(new_ig)}
            for s in exclusion_slots(old_ig):
                if ((ek := _exclusion_key(s)), getattr(s, "wait_key", None)) not in new_keys: dropped.append(s); (smeta.pop((k, ek), None) if not any(nek == ek for nek, _ in new_keys) else None)
            if new_ig: table[k] = (e_route, _rewrap_pin(e_pin, new_ig, acting=getattr(e_pin, "acting_pin", acting)))
            else: table.pop(k, None); kgen.pop(k, None)
    if isinstance(ex_map, dict) and (ex_key := (role if acting else hp)) in ex_map and (new_ex := _drop_invalidated_fallback_exclusions(watched_role, row, old_ex := ex_map[ex_key])) != old_ex:
        new_keys = {(_exclusion_key(s), getattr(s, "wait_key", None)) for s in exclusion_slots(new_ex)}
        for s in exclusion_slots(old_ex):
            if ((ek := _exclusion_key(s)), getattr(s, "wait_key", None)) not in new_keys: dropped.append(s); (smeta.pop((ex_key, ek), None) if not any(nek == ek for nek, _ in new_keys) else None)
        if new_ex: ex_map[ex_key] = new_ex
        else: ex_map.pop(ex_key, None); (kgen.pop(ex_key, None) if not acting else None)
    if dropped: _record_pruned_exclusions(ctx, merge_exclusions(*dropped))
from ouroboros.llm_helper_window import validate_wait_entry_fallback as validate_wait_entry_fallback  # noqa: E402
def check_fallback_slot(ctx: Any, role: str, target_role: str, model: str, use_local: bool, *, overrides: Mapping | None = None, ignored: tuple = (), pin: Any = None, exact_binding: tuple | None = None, allow_excluded: bool = True, round_wake: bool | None = None, cause: Exception | None = None) -> tuple | None:
    """Validate a configured ``fallback:N`` slot inside an active ``live_route_scope``; raise ``ROUTE_MOVED_WAKE`` on drift."""
    if not target_role.startswith("fallback:") or is_acting_forced_call() or role in (overrides or {}) or is_adopted_fallback(ctx, role, model, use_local): return None
    if allow_excluded and _ignored_switch_stands(target_role, ignored): return None
    fb = fallback_slot_binding(target_role)
    if fb and (same_route_binding(fb, exact_binding) if exact_binding is not None else _same_route_dest(fb, (str(model or ""), bool(use_local)))): return fb
    from ouroboros.model_wait import ModelWaitInterrupted; from ouroboros.route_choice import ROUTE_MOVED_WAKE
    if ignored and ctx is not None: carry_excluded_pin(ctx, role, (str(model or ""), bool(use_local)), pin, acting=is_acting_round_call(role, round_wake=round_wake))
    raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role, cause=cause)
def _checks_followed_route(waiter: Any, role: str, *, round_wake: bool | None = None) -> bool:
    """Whether this call belongs to the task's followed round rather than an independent helper slot."""
    if waiter is None: return False
    from ouroboros.route_choice import _HELPER_SLOT_ROLES, follows
    if is_acting_round_call(role, round_wake=round_wake): return True
    if role in _HELPER_SLOT_ROLES or role == "heavy" or role.startswith("fallback:"): return False
    ctx = getattr(waiter, "tool_context", None)
    return bool(follows(getattr(ctx, "route_choice", None)) or getattr(ctx, "_primary_trial_follows", None))
def _helper_call_follows_settings(waiter: Any, role: str, *, round_wake: bool | None = None) -> bool:
    """Whether THIS call (not an acting round) is a Settings-following helper slot that may auto-rebind."""
    from ouroboros.route_choice import _helper_role_follows_settings
    return _helper_role_follows_settings(waiter, role) and not is_acting_round_call(role, round_wake=round_wake)
def wait_slot_followed(waiter: Any, role: str, model: str, use_local: bool, watch_state: Mapping[str, Any],
                       settings_origin: tuple | None, *, round_wake: bool, follow_settings: bool = True) -> bool:
    """Call-local provenance: True only when THIS non-round helper call originated on Settings's live role slot."""
    if not follow_settings or not _helper_call_follows_settings(waiter, role, round_wake=round_wake): return False
    if settings_origin is not None: return True
    se = watch_state.get("slot_entry")
    return se is not None and se[0] == role and _same_route_dest(se[1], (str(model or ""), bool(use_local)))
def _revalidates_verified(pin: Any, role: str) -> bool:
    """Whether a ``verified_retry`` pin must be revalidated against live Settings (Settings-derived or fallback)."""
    if not getattr(pin, "verified_retry", False): return False
    return (getattr(pin, "settings_binding", None) is not None or role.startswith("fallback:")
            or any(str(item[0]).startswith("fallback:") for item in exclusion_slots(getattr(pin, "ignored_slot", ()))))
def reconcile_route_pin(route: dict | None, origin: tuple | None, *, usage: Any = None,
                        error: Any = None) -> tuple[dict | None, tuple | None]:
    """Reconcile projected route/origin with the physical request's ``requested_profile`` (preserving Auto ``""``)."""
    if route is None: return None, origin
    cx = ((usage if isinstance(usage, dict) else None) or getattr(error, "usage", None) or {}).get("claudexor")
    sent = (cx["requested_profile"] if isinstance(cx, dict) and "requested_profile" in cx
            else getattr(error, "requested_profile", None) if error is not None else None)
    if sent is None: return route, origin
    pin = str(sent or "")
    return {**route, "credential_profile_id": pin}, ((origin[0], origin[1], pin) if origin is not None else None)
def _live_followed_account_drifted(waiter: Any, ctx: Any, role: str, target_role: str, model: str, use_local: bool, pin: Any, ignored: tuple, *, round_wake: bool | None = None) -> bool:
    ad = is_adopted_fallback(ctx, role, model, use_local)
    if not (_checks_followed_route(waiter, role, round_wake=round_wake) or ad): return False
    eff_role = _effective_followed_role(ctx, role, target_role)
    if ignored and (_ignored_switch_stands(target_role, ignored) or (eff_role != target_role and _ignored_switch_stands(eff_role, ignored))): return False
    if slot_foreign_account(eff_role, model, use_local, any_dest=not getattr(pin, "follow_settings", True) or ad): return False
    from ouroboros.model_slots import kept_route_binding
    if not (live := kept_route_binding(model, use_local, eff_role)): return False
    if ignored and (slot_is_excluded(target_role, live, ignored) or slot_is_excluded(eff_role, live, ignored)): return False
    return live[2] != str(pin).strip()
def returning_primary_moved(owner: Any) -> bool:
    """Whether an active returning-primary trial's followed Settings slot moved before physical dispatch."""
    if owner is None or _HELPER_CALL_KEYS.get() is not None: return False
    ctx = getattr(owner, "tool_context", None)
    ptf = getattr(ctx, "_primary_trial_follows", None)
    if not (isinstance(ptf, tuple) and len(ptf) == 2 and ptf[0]) or ptf[0] in (getattr(owner, "overrides", None) or {}): return False
    from ouroboros.route_choice import live_route_scope
    with live_route_scope():
        return followed_route_moved(ctx, ignored_slot=carried_ignored_slot(ctx, ptf[0], reconcile=False), reconcile=False)
def _unwrapped_followed_moved(waiter: Any, ctx: Any, role: str, target_role: str, route: tuple[str, bool], ignored: tuple, *, round_wake: bool | None = None) -> bool:
    if role.startswith("fallback:") or target_role.startswith("fallback:"): return False
    from ouroboros.provider_models import provider_for_model
    ptf = getattr(ctx, "_primary_trial_follows", None)
    is_ptf = isinstance(ptf, tuple) and len(ptf) == 2 and bool(ptf[0])
    if (not is_ptf and provider_for_model(route[0], use_local=route[1]) != "claudexor") or not (_checks_followed_route(waiter, role, round_wake=round_wake) and followed_route_moved(ctx, ignored_slot=ignored, reconcile=False)): return False
    from ouroboros.route_choice import following_route, follows
    fl = str(ptf[0]) if is_ptf else follows(getattr(ctx, "route_choice", None))
    return not fl or not _same_route_dest(following_route(fl), route)
def _raise_stale_verified_route(waiter: Any, role: str, watched_role: str, model: str, use_local: bool, *,
                                current_pin: str = "", round_wake: bool | None = None, pin: Any = None,
                                follow_settings: bool = True, reconcile: bool = True) -> None:
    from ouroboros.llm_claudexor_inputs import adopted_verified_pin_ok
    from ouroboros.model_slots import kept_route_binding; from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.route_choice import ROUTE_MOVED_WAKE, _slot_role_binding; from ouroboros.usage_accounting import current_physical_attempt_context
    ignored, ctx_w = getattr(pin, "ignored_slot", ()), getattr(waiter, "tool_context", None)
    if watched_role.startswith("fallback:") and adopted_verified_pin_ok(ctx_w, role, watched_role, str(model or ""), bool(use_local), current_pin, ignored): return
    if watched_role.startswith("fallback:") or (_checks_followed_route(waiter, role, round_wake=round_wake) and followed_route_moved(ctx_w, ignored_slot=ignored, reconcile=reconcile)):
        if waiter is not None and ignored: carry_excluded_pin(ctx_w, role, (str(model or ""), bool(use_local)), pin, acting=is_acting_round_call(role, round_wake=round_wake))
        raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
    if follow_settings and watched_role == role and _helper_call_follows_settings(waiter, role, round_wake=round_wake):
        if (current := _slot_role_binding(role)) and not _same_route_dest(current, (str(model or ""), bool(use_local))):
            error = ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role); error.helper_rebind = current; raise error
    eff_role = _effective_followed_role(ctx_w, role, watched_role, acting=_checks_followed_route(waiter, role, round_wake=round_wake))
    if (is_acting_round_call(role, round_wake=round_wake) or current_physical_attempt_context() is not None) and not slot_foreign_account(eff_role, str(model or ""), bool(use_local), any_dest=not follow_settings):
        if (live := kept_route_binding(str(model or ""), bool(use_local), eff_role)[2:]) and live[0] != current_pin:
            if waiter is not None and ignored: carry_excluded_pin(ctx_w, role, (str(model or ""), bool(use_local)), pin, acting=is_acting_round_call(role, round_wake=round_wake))
            raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
def send_account_pin(role: str, model: Any, override: Optional[str]) -> str:
    """Resolve the network send pin in one coherent Settings reading, stamping whether the followed slot moved."""
    from ouroboros.model_wait import ModelWaitInterrupted, current_model_wait
    from ouroboros.route_choice import ROUTE_MOVED_WAKE, _slot_role_binding, live_route_scope
    with live_route_scope():
        if inc := getattr(override, "incompatible_reason", ""):
            from ouroboros.llm_attempt import ConnectionUnavailable; raise ConnectionUnavailable(str(model or "")[:120], inc)
        if isinstance(st := _HELPER_CALL_KEYS.get(), dict): st["frozen"] = True
        if (waiter := current_model_wait()) is not None and (override is None or getattr(override, "settings_binding", None) is not None or getattr(override, "unsettled_provisional", False) or getattr(override, "ignored_slot", ()) or getattr(override, "verified_retry", False)):
            override = reconcile_dispatch_pin(waiter, role, (str(model or ""), False), override, round_wake=is_acting_round_call(role), drain=False)
        if getattr(override, "unsettled_provisional", False): guard_provisional_plan(waiter, role, (str(model or ""), False), override); return override.strip()
        unresolved, revalidates = bool(getattr(override, "unresolved_hold", False)), _revalidates_verified(override, role)
        settings_wrapped = override is not None and getattr(override, "settings_binding", None) is not None
        if override is not None and not unresolved and not revalidates and not settings_wrapped: return override.strip()
        from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, model_role_option
        ignored = getattr(override, "ignored_slot", ()); target_role = _exclusion_role(ignored, role)
        if unresolved:
            if revalidates and verified_retry_pin_stands(override, role): return override.strip()
            if ignored and exclusion_stands(override, role):
                carry_excluded_pin(getattr(waiter, "tool_context", None), role, (str(model or ""), False), override, acting=is_acting_round_call(role))
                raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
            try: model_role_option(MODEL_ACCOUNTS_KEY, target_role, model=model, use_local=False)
            except Exception as error:
                if _checks_followed_route(waiter, role) and followed_route_moved(getattr(waiter, "tool_context", None), ignored_slot=ignored, reconcile=False): error._following_moved = True
                raise
            if waiter is not None and ignored: carry_excluded_pin(getattr(waiter, "tool_context", None), role, (str(model or ""), False), override, acting=is_acting_round_call(role))
            raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
        if revalidates:
            if verified_retry_pin_stands(override, role):
                ctx_v = getattr(waiter, "tool_context", None)
                ovr_v = waiter is not None and _override_matches(waiter, role, (str(model or ""), False), override)
                act_v = is_acting_round_call(role) or getattr(override, "acting_pin", None) is True
                if waiter is not None and ctx_v is not None and not ovr_v and (is_adopted_fallback(ctx_v, role, str(model or ""), False) or act_v or _checks_followed_route(waiter, role)) and (_plan_is_unverified(ctx_v, role, (str(model or ""), False)) or (_fitted_plan_pin(ctx_v, role, (str(model or ""), False)) is not None and not _plan_pin_matches(getattr(ctx_v, "context_fit_plan", None), override.strip()))): ctx_v._account_fit_drifted = True; raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                return override.strip()
            follow_ov = getattr(override, "follow_settings", True)
            _raise_stale_verified_route(waiter, role, target_role, str(model or ""), False, current_pin=override.strip(), pin=override, follow_settings=follow_ov, reconcile=False)
            if slot_foreign_account(target_role, str(model or ""), False, any_dest=not follow_ov or is_adopted_fallback(getattr(waiter, "tool_context", None), role, str(model or ""), False)): return override.strip()
        elif settings_wrapped:
            ctx_w, ov_w = getattr(waiter, "tool_context", None), getattr(waiter, "overrides", None)
            if waiter is not None: check_fallback_slot(ctx_w, role, target_role, str(model or ""), False, overrides=ov_w, ignored=ignored, pin=override, exact_binding=override.settings_binding)
            if _checks_followed_route(waiter, role) and followed_route_moved(ctx_w, ignored_slot=ignored, reconcile=False):
                if ignored: carry_excluded_pin(ctx_w, role, (str(model or ""), False), override, acting=is_acting_round_call(role))
                raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
            if getattr(override, "follow_settings", True) and _helper_call_follows_settings(waiter, role):
                current = _slot_role_binding(role)
                if current and not same_route_binding(current, (str(model or ""), False, override.strip())):
                    all_ig = merge_exclusions(ignored, carried_ignored_slot(ctx_w, role, acting=False, reconcile=False) if ctx_w is not None else ())
                    if not (_ignored_switch_stands(role, all_ig) or slot_is_excluded(role, current, all_ig)):
                        error = ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role); error.helper_rebind = current; raise error
            ovr_w, act_w = (waiter is not None and _override_matches(waiter, role, (str(model or ""), False), override)), (is_acting_round_call(role) or getattr(override, "acting_pin", None) is True)
            if waiter is not None and ctx_w is not None and not ovr_w and pin_is_excluded(role, (str(model or ""), False), override, carried_ignored_slot(ctx_w, role, acting=act_w, reconcile=False)): raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
            if waiter is not None and ctx_w is not None and not ovr_w and (is_adopted_fallback(ctx_w, role, str(model or ""), False) or act_w or _checks_followed_route(waiter, role)) and (_plan_is_unverified(ctx_w, role, (str(model or ""), False)) or (_fitted_plan_pin(ctx_w, role, (str(model or ""), False)) is not None and not _plan_pin_matches(getattr(ctx_w, "context_fit_plan", None), override.strip()))): ctx_w._account_fit_drifted = True; raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
            if _live_followed_account_drifted(waiter, ctx_w, role, target_role, str(model or ""), False, override, ignored):
                if ctx_w is not None: ctx_w._account_fit_drifted = True
                if ignored and ctx_w is not None: carry_excluded_pin(ctx_w, role, (str(model or ""), False), override, acting=is_acting_round_call(role))
                raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
            remember_adopted_fallback_pin(ctx_w, role, (str(model or ""), False), override.strip()); return override.strip()
        ctx_w, ov_w = getattr(waiter, "tool_context", None), getattr(waiter, "overrides", None)
        ovr_hit = waiter is not None and _override_matches(waiter, role, (str(model or ""), False), override)
        if waiter is not None: check_fallback_slot(ctx_w, role, target_role, str(model or ""), False, overrides=ov_w, ignored=ignored, pin=override)
        if waiter is not None and not ovr_hit and is_adopted_fallback(ctx_w, role, str(model or ""), False) and slot_foreign_account(target_role, str(model or ""), False, any_dest=True):
            from ouroboros.llm_claudexor_inputs import resolve_adopted_foreign_pin
            if (a_pin := resolve_adopted_foreign_pin(waiter, ctx_w, role, str(model or ""), False, ignored)) is not None: return a_pin
        try: pin = model_role_option(MODEL_ACCOUNTS_KEY, target_role, model=model, use_local=False)
        except Exception as error:
            if _checks_followed_route(waiter, role) and followed_route_moved(ctx_w, ignored_slot=ignored, reconcile=False): error._following_moved = True
            raise
        if waiter is not None and not ovr_hit:
            act_s, ad_s = is_acting_round_call(role), is_adopted_fallback(ctx_w, role, str(model or ""), False)
            if (fit_drift := (ad_s or act_s or _checks_followed_route(waiter, role)) and (_plan_is_unverified(ctx_w, role, (str(model or ""), False)) or (_fitted_plan_pin(ctx_w, role, (str(model or ""), False)) is not None and not _plan_pin_matches(getattr(ctx_w, "context_fit_plan", None), str(pin or ""))))) and ctx_w is not None: ctx_w._account_fit_drifted = True
            if fit_drift or _unwrapped_followed_moved(waiter, ctx_w, role, target_role, (str(model or ""), False), ignored) or live_slot_unusable(ctx_w, role, (str(model or ""), False, str(pin or "")), acting=act_s, reconcile=False) or (act_s and _pin_retry_after_held(ctx_w, (str(model or ""), False), str(pin or ""))): raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
            remember_adopted_fallback_pin(ctx_w, role, (str(model or ""), False), str(pin or ""))
        return pin
def route_projection_pin(context: Any, role: str, model: str, use_local: bool, account: Optional[str], *,
                         round_wake: bool, follow_settings: bool = True) -> tuple[str, tuple[str, bool, str] | None]:
    """Resolve the preliminary route-projection pin and call-local Settings-slot provenance in one coherent reading."""
    drain_owed_custody()
    from ouroboros.model_wait import ModelWaitInterrupted; from ouroboros.route_choice import ROUTE_MOVED_WAKE, _slot_role_binding, live_route_scope
    with live_route_scope():
        if inc := getattr(account, "incompatible_reason", ""):
            from ouroboros.llm_attempt import ConnectionUnavailable; raise ConnectionUnavailable(str(model or "")[:120], inc)
        route = (str(model or ""), bool(use_local))
        account = reconcile_dispatch_pin(context, role, route, account, round_wake=round_wake, drain=False, follow_settings=follow_settings)
        ovr_hit = _override_matches(context, role, route, account)
        s_origin = None if ovr_hit else getattr(account, "settings_binding", None)
        if getattr(account, "unsettled_provisional", False):
            guard_provisional_plan(context, role, route, account, round_wake=round_wake); check_active_forced_retry_after(role, model, bool(use_local), str(account), account=account); return account, s_origin
        unresolved, revalidates = bool(getattr(account, "unresolved_hold", False)), _revalidates_verified(account, role)
        settings_wrapped = account is not None and getattr(account, "settings_binding", None) is not None
        if account is not None and not unresolved and not revalidates and not settings_wrapped:
            check_active_forced_retry_after(role, model, bool(use_local), str(account), account=account); return str(account), s_origin
        from ouroboros.failure_classification import raise_following_moved; from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, kept_route_binding, model_role_option
        ignored = getattr(account, "ignored_slot", ()); target_role = _exclusion_role(ignored, role)
        if unresolved:
            if revalidates and verified_retry_pin_stands(account, role):
                check_active_forced_retry_after(role, model, bool(use_local), account, account=account); return account, s_origin
            if ignored and exclusion_stands(account, role):
                carry_excluded_pin(getattr(context, "tool_context", None), role, route, account, acting=is_acting_round_call(role, round_wake=round_wake))
                raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
            try: model_role_option(MODEL_ACCOUNTS_KEY, target_role, model=model, use_local=use_local)
            except Exception as error:
                raise_following_moved(error, getattr(context, "tool_context", None), role, round_wake=round_wake); raise
            if ignored: carry_excluded_pin(getattr(context, "tool_context", None), role, route, account, acting=is_acting_round_call(role, round_wake=round_wake))
            raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
        if revalidates:
            if verified_retry_pin_stands(account, role):
                ctx_v = getattr(context, "tool_context", None)
                act_v = is_acting_round_call(role, round_wake=round_wake) or getattr(account, "acting_pin", None) is True
                if not ovr_hit and ctx_v is not None and (is_adopted_fallback(ctx_v, role, model, bool(use_local)) or act_v) and (_plan_is_unverified(ctx_v, role, route) or (_fitted_plan_pin(ctx_v, role, route) is not None and not _plan_pin_matches(getattr(ctx_v, "context_fit_plan", None), str(account).strip()))): ctx_v._account_fit_drifted = True; raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                check_active_forced_retry_after(role, model, bool(use_local), account, account=account); return account, s_origin
            _raise_stale_verified_route(context, role, target_role, model, bool(use_local),
                                        current_pin=str(account), round_wake=round_wake, pin=account, follow_settings=follow_settings, reconcile=False)
            if slot_foreign_account(target_role, model, bool(use_local), any_dest=not follow_settings or is_adopted_fallback(getattr(context, "tool_context", None), role, model, bool(use_local))):
                check_active_forced_retry_after(role, model, bool(use_local), str(account), account=account); return account, s_origin
            if settings_wrapped and (is_adopted_fallback(ctx_r := getattr(context, "tool_context", None), role, model, bool(use_local)) or _checks_followed_route(context, role, round_wake=round_wake)) and same_route_binding(kept_route_binding(*route, _effective_followed_role(ctx_r, role, target_role, acting=_checks_followed_route(context, role, round_wake=round_wake))), (*route, str(account))):
                check_active_forced_retry_after(role, model, bool(use_local), str(account), account=account)
                return settings_pin(str(account), (*route, str(account)), restore_none=bool(getattr(account, "restore_none", False)), ignored_slot=ignored, follow_settings=follow_settings, acting_pin=getattr(account, "acting_pin", is_acting_round_call(role, round_wake=round_wake))), (*route, str(account))
        elif settings_wrapped:
            ctx_c, ov_c = getattr(context, "tool_context", None), getattr(context, "overrides", None)
            check_fallback_slot(ctx_c, role, target_role, model, bool(use_local), overrides=ov_c, ignored=ignored, pin=account, exact_binding=account.settings_binding, round_wake=round_wake)
            if _checks_followed_route(context, role, round_wake=round_wake) and followed_route_moved(ctx_c, ignored_slot=ignored, reconcile=False):
                if ignored: carry_excluded_pin(ctx_c, role, route, account, acting=is_acting_round_call(role, round_wake=round_wake))
                raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
            if follow_settings and getattr(account, "follow_settings", True) and _helper_call_follows_settings(context, role, round_wake=round_wake):
                current = _slot_role_binding(role)
                if current and not same_route_binding(current, (*route, str(account))):
                    all_ig = merge_exclusions(ignored, carried_ignored_slot(ctx_c, role, acting=False, reconcile=False) if ctx_c is not None else ())
                    if not (_ignored_switch_stands(role, all_ig) or slot_is_excluded(role, current, all_ig)):
                        error = ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role); error.helper_rebind = current; raise error
            act_c = is_acting_round_call(role, round_wake=round_wake) or getattr(account, "acting_pin", None) is True
            if not ovr_hit and ctx_c is not None and pin_is_excluded(role, route, account, carried_ignored_slot(ctx_c, role, acting=act_c, reconcile=False)): raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
            if not ovr_hit and ctx_c is not None and (is_adopted_fallback(ctx_c, role, model, bool(use_local)) or act_c) and (_plan_is_unverified(ctx_c, role, route) or (_fitted_plan_pin(ctx_c, role, route) is not None and not _plan_pin_matches(getattr(ctx_c, "context_fit_plan", None), str(account).strip()))): ctx_c._account_fit_drifted = True; raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
            if _live_followed_account_drifted(context, ctx_c, role, target_role, model, bool(use_local), account, ignored, round_wake=round_wake):
                if ctx_c is not None: ctx_c._account_fit_drifted = True
                if ignored and ctx_c is not None: carry_excluded_pin(ctx_c, role, route, account, acting=is_acting_round_call(role, round_wake=round_wake))
                raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
            check_active_forced_retry_after(role, model, bool(use_local), str(account), account=account)
            remember_adopted_fallback_pin(ctx_c, role, route, str(account)); return (account if not ovr_hit else str(account)), s_origin
        ctx_c, ov_c = getattr(context, "tool_context", None), getattr(context, "overrides", None)
        fb_slot = check_fallback_slot(ctx_c, role, target_role, model, bool(use_local), overrides=ov_c, ignored=ignored, pin=account, round_wake=round_wake)
        if not ovr_hit and is_adopted_fallback(ctx_c, role, *route) and slot_foreign_account(target_role, model, bool(use_local), any_dest=True):
            from ouroboros.llm_claudexor_inputs import resolve_adopted_foreign_pin
            if (a_pin := resolve_adopted_foreign_pin(context, ctx_c, role, model, bool(use_local), ignored)) is not None:
                check_active_forced_retry_after(role, model, bool(use_local), a_pin); return a_pin, (model, bool(use_local), a_pin)
        try: pin = model_role_option(MODEL_ACCOUNTS_KEY, target_role, model=model, use_local=use_local)
        except Exception as error:
            raise_following_moved(error, ctx_c, role, round_wake=round_wake); raise
        act_p, ad_p = is_acting_round_call(role, round_wake=round_wake), is_adopted_fallback(ctx_c, role, model, bool(use_local))
        if (fit_drift := not ovr_hit and (ad_p or act_p) and (_plan_is_unverified(ctx_c, role, route) or (_fitted_plan_pin(ctx_c, role, route) is not None and not _plan_pin_matches(getattr(ctx_c, "context_fit_plan", None), str(pin or ""))))) and ctx_c is not None: ctx_c._account_fit_drifted = True
        if fit_drift or (not ovr_hit and (_unwrapped_followed_moved(context, ctx_c, role, target_role, route, ignored, round_wake=round_wake) or live_slot_unusable(ctx_c, role, (*route, str(pin or "")), acting=act_p, reconcile=False) or (act_p and _pin_retry_after_held(ctx_c, route, str(pin or ""))))): raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
        check_active_forced_retry_after(role, model, bool(use_local), str(pin or ""))
        if not ovr_hit: remember_adopted_fallback_pin(ctx_c, role, route, str(pin or ""))
        origin = (model, bool(use_local), str(pin or "")) if fb_slot is not None else None
        if origin is None and _helper_call_follows_settings(context, role, round_wake=round_wake):
            slot = _slot_role_binding(role)
            from ouroboros.provider_models import provider_for_model
            if (slot and _same_route_dest(slot, (model, use_local))) or (not follow_settings and (pin or provider_for_model(model, use_local=bool(use_local)) == "claudexor")):
                origin = (model, bool(use_local), str(pin or ""))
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
    origin = None if _override_matches(waiter, role, (kwargs["model"], bool(kwargs.get("use_local"))), given) else (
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
    if not callable(read_rows := getattr(waiter, "read_rows", None)): return {}, False
    try: return (read_rows() or {}), False
    except Exception as exc:
        from ouroboros.store import StoreBusy
        if isinstance(exc, StoreBusy): return {}, True
        raise

def _read_canonical_row(waiter: Any, wait_id: str) -> tuple[dict, bool]:
    rows, busy = read_canonical_rows(waiter); return ({} if busy else (rows.get(wait_id) or {})), busy

def _main_save_slot_from_row(row: dict) -> tuple:
    if not row or not (rid := row.get("_main_settings_save_request_id")): return ()
    binding = row.get("_main_settings_save_binding")
    if isinstance(binding, (list, tuple)) and len(binding) == 3: raw = ("main", str(binding[0] or ""), bool(binding[1]), str(binding[2] or ""))
    else:
        from ouroboros.route_choice import _slot_role_binding
        raw = ("main", *_slot_role_binding("main"))
    return _tag_slot(raw, wait_key=(str(row.get("wait_id") or ""), str(rid)) if row.get("wait_id") else None)

def main_save_slot(role: str, row: dict) -> tuple: return _main_save_slot_from_row(row) if role == "main" else ()

def main_save_stands(role: str, watched_role: str, row: dict) -> bool:
    if role != "main" or not row.get("_main_settings_save_request_id"): return False
    from ouroboros.route_choice import live_route_scope
    with live_route_scope(): return _ignored_switch_stands(watched_role, _main_save_slot_from_row(row))

def verified_retry_pin_stands(pin: Any, role: str) -> bool:
    return bool(getattr(pin, "verified_retry", False)) and (not getattr(pin, "ignored_slot", ()) or exclusion_stands(pin, role))

def verified_retry_stands(resumed: Any, role: str) -> bool:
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
    watched_role, follow = _exclusion_role(ignored, role), bool(kwargs.get("follow_settings_slot", True) and getattr(pin, "follow_settings", True))
    model, local = kwargs["model"], bool(kwargs.get("use_local"))
    with live_route_scope():
        if not is_verified:
            if follow and _helper_call_follows_settings(waiter, role):
                current = _slot_role_binding(role)
                if current and not _same_route_dest(current, (model, local)) and not _ignored_switch_stands(role, ignored):
                    return apply_wait_rebind(kwargs, current)
            return kwargs
        if verified_retry_pin_stands(pin, role): return kwargs
        if not _revalidates_verified(pin, role): return {**kwargs, "model_account_override": str(pin)}
        if watched_role.startswith("fallback:") or (_checks_followed_route(waiter, role) and followed_route_moved(getattr(waiter, "tool_context", None), ignored_slot=ignored)):
            if ignored: carry_excluded_pin(getattr(waiter, "tool_context", None), role, (model, local), pin, acting=is_acting_round_call(role))
            raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
        if follow and watched_role == role and _helper_call_follows_settings(waiter, role):
            current = _slot_role_binding(role)
            if current and not _same_route_dest(current, (model, local)): return apply_wait_rebind(kwargs, current)
        restore_none, act_p = bool(getattr(pin, "restore_none", False)), (getattr(pin, "acting_pin", None) if getattr(pin, "acting_pin", None) is not None else is_acting_round_call(role))
        if slot_foreign_account(watched_role, model, local, any_dest=not follow):
            return {**kwargs, "model_account_override": settings_pin(str(pin), (model, local, str(pin)), restore_none=restore_none, ignored_slot=ignored, follow_settings=follow, acting_pin=act_p)}
        live = kept_route_binding(model, local, watched_role)[2:]
        if live: return {**kwargs, "model_account_override": settings_pin(live[0], (model, local, live[0]), restore_none=restore_none, ignored_slot=ignored, follow_settings=follow, acting_pin=act_p)}
        return kwargs


def poll_wait_control(waiter: Any, role: str, error: Exception, owner_model_wake: bool, callback: Any) -> tuple[str | None, bool]:
    """Read wait control/pause/wake authorities; return ``(None, True)`` on transient ``StoreBusy`` contention."""
    from ouroboros.owner_model import waiting_wake; from ouroboros.store import StoreBusy
    drain_owed_custody()
    try: control = (waiter.control_reason() or waiter.pre_dispatch_pause() or (waiting_wake(waiter) if owner_model_wake else None) or (callback() if callback else None))
    except StoreBusy: return None, True
    return (str(control) if control else None), False


def _main_save_ignored_slot(waiter: Any, wait_id: str) -> tuple[tuple, bool]:
    """Exact binding of an in-flight or rolled-back Main save marker on ``wait_id``, plus ``busy`` flag."""
    row, busy = _read_canonical_row(waiter, wait_id)
    if busy: return (), True
    if not row or not waiter._owns_wait(row) or row.get("state") != "waiting": return (), False
    return _main_save_slot_from_row(row), False


def reconcile_exclusion(role: str, row: dict, ignored_slot: tuple) -> tuple:
    """Merge a closing wait's atomic prior snapshot and Main save marker with prior exclusions without losing any."""
    return merge_exclusions(_row_unapplied_exclusion(role, row.pop("_resolved_prior", None)), main_save_slot(role, row), ignored_slot)


def carry_wait_exclusion(waiter: Any, role: str, from_settings: bool, kwargs: dict, account_intent: str, excluded: tuple, *, round_wake: bool | None = None, prune_row: tuple | None = None, watched_role: str = "", reconcile: bool = True, owner_id: str = "", fixed_gen: int | None = None) -> None:
    """Preserve a waiting call's standing exclusion onto ``tool_context`` across a passive ``ROUTE_MOVED_WAKE``."""
    ctx = getattr(waiter, "tool_context", None)
    if not (from_settings and ctx is not None): return
    model, local, acting, target_role = kwargs["model"], bool(kwargs.get("use_local")), is_acting_round_call(role, round_wake=round_wake), (watched_role or role)
    with _reconcile_lock(waiter if waiter is not None else ctx):
        if reconcile: _carried_table(ctx, reconcile=False, waiter=waiter); _reconcile_staged_unsettled(ctx, waiter=waiter)
        if target_role.startswith("fallback:") and (excluded or prune_row is not None or carried_ignored_slot(ctx, target_role, acting=acting, reconcile=False)):
            from ouroboros.route_choice import live_route_scope
            if prune_row is None:
                with live_route_scope(): prune_row = _fallback_watch_row(target_role)
            _prune_carried_fallback_exclusions(ctx, role, target_role, prune_row, acting=acting)
            if (rem := _drop_invalidated_fallback_exclusions(target_role, prune_row, excluded)) != excluded:
                rem_keys = {(_exclusion_key(s), getattr(s, "wait_key", None)) for s in exclusion_slots(rem)}
                _record_pruned_exclusions(ctx, merge_exclusions(*(s for s in exclusion_slots(excluded) if (_exclusion_key(s), getattr(s, "wait_key", None)) not in rem_keys)))
                excluded = rem
        remember_adopted_fallback_pin(ctx, role, (model, local), account_intent)
        if not excluded: return
        pin = verified_retry_kwargs(kwargs, account_intent, True, from_settings=True, ignored_slot=excluded, role=role)["model_account_override"]
        carry_excluded_pin(ctx, role, (model, local), pin, acting=acting, owner_id=owner_id, fixed_gen=fixed_gen)


def keep_verified_retry(watched_role: str, model: str, use_local: bool, excluded: tuple) -> bool:
    """Whether ``excluded`` still stands or requires one-shot ``verified_retry`` revalidation."""
    if not excluded: return False
    from ouroboros.model_slots import kept_route_binding; from ouroboros.route_choice import live_route_scope
    with live_route_scope():
        if not watched_role.startswith("fallback:"): return not slot_foreign_account(watched_role, model, use_local)
        return _ignored_switch_stands(watched_role, excluded) or (not slot_foreign_account(watched_role, model, use_local) and not kept_route_binding(model, use_local, watched_role))


def finish_wait_retry(waiter: Any, role: str, from_settings: bool, kwargs: dict, admitted_pin: str,
                      keep_v: bool, excluded: tuple, slot_followed: bool, *, round_wake: bool | None = None) -> dict:
    """Build retry kwargs on wait completion and record any standing exclusion on ``tool_context`` for recovery."""
    acting = is_acting_round_call(role, round_wake=round_wake)
    filtered = _filter_self_exclusion(role, (kwargs["model"], bool(kwargs.get("use_local"))), admitted_pin, excluded)
    out = verified_retry_kwargs(kwargs, admitted_pin, keep_v if (not excluded or filtered) else False,
                                from_settings=from_settings, ignored_slot=filtered, slot_followed=slot_followed, role=role, acting_pin=acting)
    if from_settings and (ctx := getattr(waiter, "tool_context", None)) is not None:
        remember_adopted_fallback_pin(ctx, role, (out["model"], bool(out.get("use_local"))), admitted_pin)
        if filtered:
            stored = carry_excluded_pin(ctx, role, (out["model"], bool(out.get("use_local"))), out.get("model_account_override"), acting=acting)
            if stored is not None and getattr(stored, "ignored_slot", ()) and out.get("model_account_override") is not None:
                out["model_account_override"] = _rewrap_pin(out["model_account_override"], stored.ignored_slot)
    return out


def finish_chat_route(context: Any, values: dict, route: dict | None, usage: dict) -> None:
    drain_owed_custody()
    usage["model_role_route"], _ = reconcile_route_pin(route, None, usage=usage)
    from ouroboros.route_choice import _HELPER_SLOT_ROLES
    role = str(values.get("model_role") or "")
    if context is not None and not is_acting_round_call(role) and (role in _HELPER_SLOT_ROLES or role == "heavy"):
        ov = values.get("model_account_override")
        from_s = ov is None or getattr(ov, "settings_binding", None) is not None or bool(getattr(ov, "ignored_slot", ())) or bool(getattr(ov, "unsettled_provisional", False))
        with _reconcile_lock(context):
            st, tctx, to_clear = _HELPER_CALL_KEYS.get(), getattr(context, "tool_context", None), []
            if from_s:
                m, r = str(values.get("model") or ""), usage.get("model_role_route")
                r_route = (m, bool(values.get("use_local"))) if m else None
                r_pin = (str(r.get("credential_profile_id") or "") if isinstance(r, Mapping) else (str(ov) if ov is not None else None)) if m else None
                to_clear.append((r_route, r_pin, st["gen"] if isinstance(st, Mapping) else None, "", st.get("peers", ()) if isinstance(st, Mapping) else ()))
            if isinstance(st, Mapping) and st.get("id"): to_clear.append((None, None, None, st["id"], ()))
            if to_clear:
                if (getattr(context, "_active_helper_calls", None) or {}).get(role, 0) <= 1:
                    for cr, cp, mg, oid, ex_own in to_clear: clear_carried_excluded_pin(tctx, role, helper=True, route=cr, pin=cp, max_gen=mg, owner_id=oid, exclude_owners=ex_own)
                    for cr, cp, mg, oid, ex_own in list((getattr(context, "_deferred_helper_clears", None) or {}).pop(role, ())): clear_carried_excluded_pin(tctx, role, helper=True, route=cr, pin=cp, max_gen=mg, owner_id=oid, exclude_owners=ex_own)
                else: (context._deferred_helper_clears if isinstance(getattr(context, "_deferred_helper_clears", None), dict) else setattr(context, "_deferred_helper_clears", {}) or context._deferred_helper_clears).setdefault(role, []).extend(to_clear)

def _effective_ignored_slot(waiter: Any, wait_id: str, role: str, ignored_slot: tuple, *, from_settings: bool = False) -> tuple[tuple, bool]:
    """Union of THIS wait's own unapplied switch (unconfirmed, armed receipt-rollback, or Main rollback) and prior exclusions."""
    row, busy = _read_canonical_row(waiter, wait_id)
    if busy: return (), True
    current = ()
    if row and waiter._owns_wait(row) and row.get("state") == "waiting":
        if _switch_may_be_saved(row, owed := row.get("pending_action")): current = _switch_slot_from_row(role, row, owed)
        if role == "main": current = merge_exclusions(current, _main_save_slot_from_row(row))
    carried_ex, c_busy = carried_wait_exclusions(waiter, role, from_settings=from_settings)
    return ((), True) if c_busy else (_filter_invalidated_exclusions(getattr(waiter, "tool_context", None), merge_exclusions(current, carried_ex, ignored_slot), check_live=False), False)
def wait_poll_pin(watched_role: str, from_settings: bool, model: str, use_local: bool,
                  given: Optional[str], account_intent: str, ignored_slot: tuple = (), *, adopted: bool = False) -> tuple:
    """The effective account tuple to poll/confirm, ignoring an unconfirmed saved switch on ``watched_role``."""
    if not from_settings: return (given,)
    from ouroboros.model_slots import kept_route_binding; from ouroboros.route_choice import live_route_scope
    with live_route_scope():
        follow_g = getattr(given, "follow_settings", True)
        if _ignored_switch_stands(watched_role, ignored_slot) or ((bool(ignored_slot) or not follow_g or watched_role.startswith("fallback:")) and slot_foreign_account(watched_role, model, use_local, any_dest=not follow_g or adopted)):
            return (account_intent,)
        return kept_route_binding(model, use_local, watched_role)[2:]
def publish_unless_busy(publish_fn: Any, *args: Any, **kwargs: Any) -> tuple[Any, bool]:
    """Run ``publish_fn``; return ``(None, True)`` on transient ``StoreBusy`` so wait loops defer cleanly."""
    try: return publish_fn(*args, **kwargs), False
    except Exception as exc:
        from ouroboros.store import StoreBusy
        if isinstance(exc, StoreBusy): return None, True
        raise
def apply_wait_action(waiter: Any, row: dict, role: str, watched_role: str,
                      from_settings: bool, kwargs: dict, account_intent: str,
                      ignored_slot: tuple, error: Exception, *, slot_followed: bool = False,
                      watch_state: Mapping[str, Any] | None = None) -> tuple[str, dict | None, bool]:
    from ouroboros.model_slots import apply_wait_rebind; from ouroboros.model_wait import ModelWaitInterrupted, _SWITCH_PUBLISH_HOOK
    with waiter.lock: action = row.pop("_action", None)
    if not action: return "", None, False
    switched = action["action"] == "switch"
    applied, installed = ("model_switched" if switched else "retry_requested"), [False]
    def _install_switch(stored: dict | None = None) -> None:
        if installed[0]: return
        installed[0], act_sw = True, is_acting_round_call(role)
        with waiter.lock:
            rev = int((stored or {}).get("revision") or getattr(waiter, "revision", 0) or 0)
            revs = waiter._override_revisions if isinstance(getattr(waiter, "_override_revisions", None), dict) else setattr(waiter, "_override_revisions", {}) or waiter._override_revisions
            if role in waiter.overrides and rev < revs.get(role, 0): return
            revs[role] = rev
            waiter.overrides[role] = {"model": action["model"], "use_local": action["use_local"], "model_account_override": action["credential_profile_id"]}
            waiter.recipients[role] = dict(action.get("recipient") or {})
            if act_sw or ((getattr(waiter, "_active_helper_calls", None) or {}).get(role, 0) <= 1 and not any(r is not row and r.get("role") == role and r.get("state") == "waiting" for r in list((getattr(waiter, "waits", None) or {}).values()))):
                clear_carried_excluded_pin(getattr(waiter, "tool_context", None), role, helper=not act_sw)
    tok = _SWITCH_PUBLISH_HOOK.set((str(row.get("wait_id") or ""), str(action["request_id"]), _install_switch)) if switched else None
    try: current, busy = publish_unless_busy(waiter._publish, row, resolution=applied, applied_request_id=action["request_id"])
    finally:
        if tok is not None: _SWITCH_PUBLISH_HOOK.reset(tok)
    if busy:
        with waiter.lock: row.setdefault("_action", action)
        return "", None, True
    if current is not None:
        if waiter._owns_wait(current) and current.get("state") == "waiting": return "", None, False
        raise ModelWaitInterrupted("task_ended", role=role, cause=error)
    if switched:
        _install_switch(None)
        return applied, apply_wait_rebind(kwargs, (action["model"], action["use_local"], action["credential_profile_id"]), explicit=True), False
    return applied, manual_retry_kwargs(waiter, role, watched_role, from_settings, kwargs, account_intent, ignored_slot, row, slot_followed=slot_followed, watch_state=watch_state, cause=error), False


def verified_retry_kwargs(kwargs: dict, admitted_pin: str, keep_verified: bool, *,
                          from_settings: bool = True, ignored_slot: tuple = (),
                          slot_followed: bool = False, role: str = "", acting_pin: bool | None = None) -> dict:
    """Carry ``admitted_pin`` for one authorized retry when an unapplied switch stood, preserving Settings provenance
    and exclusions independently of the one-shot ``verified_retry`` flag."""
    prev = kwargs.get("model_account_override"); follow = bool(kwargs.get("follow_settings_slot", True) and getattr(prev, "follow_settings", True))
    act_p = acting_pin if acting_pin is not None else (is_acting_round_call(role) if role else getattr(prev, "acting_pin", None))
    restore_none = from_settings and (prev is None or bool(getattr(prev, "restore_none", False)))
    if keep_verified:
        binding = (kwargs["model"], bool(kwargs.get("use_local")), admitted_pin) if from_settings else None
        return {**kwargs, "model_account_override": settings_pin(
            admitted_pin, binding, verified_retry=True, restore_none=restore_none, ignored_slot=ignored_slot, follow_settings=follow, acting_pin=act_p)}
    if not from_settings: return {**kwargs, "model_account_override": str(prev)} if getattr(prev, "verified_retry", False) else kwargs
    if restore_none:
        if slot_followed or ignored_slot or (role or str(kwargs.get("model_role") or "")).startswith("fallback:") or not follow:
            return {**kwargs, "model_account_override": settings_pin(admitted_pin, (kwargs["model"], bool(kwargs.get("use_local")), admitted_pin), restore_none=True, ignored_slot=ignored_slot, follow_settings=follow, acting_pin=act_p)}
        return {**kwargs, "model_account_override": None} if prev is not None else kwargs
    if getattr(prev, "verified_retry", False) or getattr(prev, "settings_binding", None) is not None or ignored_slot:
        return {**kwargs, "model_account_override": settings_pin(admitted_pin, (kwargs["model"], bool(kwargs.get("use_local")), admitted_pin), ignored_slot=ignored_slot, follow_settings=follow, acting_pin=act_p)}
    return kwargs

def manual_retry_kwargs(waiter: Any, role: str, watched_role: str, from_settings: bool, kwargs: dict, account_intent: str, ignored_slot: tuple, row: dict, *, slot_followed: bool = False, watch_state: Mapping[str, Any] | None = None, cause: Exception | None = None) -> dict:
    prev = kwargs.get("model_account_override")
    from ouroboros.model_slots import apply_wait_rebind, kept_route_binding; from ouroboros.model_wait import ModelWaitInterrupted; from ouroboros.route_choice import ROUTE_MOVED_WAKE, _slot_role_binding, live_route_scope

    ctx_w, ov_w, model, local = getattr(waiter, "tool_context", None), getattr(waiter, "overrides", None), kwargs["model"], bool(kwargs.get("use_local"))
    with live_route_scope():
        main_slot = (_main_save_slot_from_row(row) or (_main_save_ignored_slot(waiter, str(row.get("wait_id") or ""))[0] if row.get("wait_id") else ())) if role == "main" and from_settings else ()
        reconciled = merge_exclusions(main_slot, ignored_slot)
        if from_settings:
            carried_ex, c_busy = carried_wait_exclusions(waiter, role, from_settings=True)
            reconciled = merge_exclusions(reconciled, carried_ex)
            if ctx_w is not None and reconciled: reconciled = _filter_invalidated_exclusions(ctx_w, reconciled, check_live=not c_busy)
            if c_busy:
                return {**kwargs, "model_account_override": settings_pin(account_intent, (model, local, account_intent), restore_none=prev is None or bool(getattr(prev, "restore_none", False)), ignored_slot=_filter_self_exclusion(role, (model, local), account_intent, reconciled), unsettled_provisional=True, follow_settings=bool(kwargs.get("follow_settings_slot", True) and getattr(prev, "follow_settings", True)), acting_pin=is_acting_round_call(role))}
        if watched_role.startswith("fallback:") and watched_role not in (ov_w or {}) and not _ignored_switch_stands(watched_role, reconciled):
            if watch_state is not None and _fallback_entry_changed(watch_state, reconciled):
                if from_settings and reconciled: carry_wait_exclusion(waiter, role, True, kwargs, account_intent, reconciled)
                raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role, cause=cause)
            check_fallback_slot(ctx_w, role, watched_role, model, local, overrides=ov_w, ignored=reconciled, pin=prev, cause=cause)
        if not from_settings:
            return {**kwargs, "model_account_override": str(prev)} if getattr(prev, "verified_retry", False) else kwargs
        if _ignored_switch_stands(watched_role, reconciled):
            return finish_wait_retry(waiter, role, True, kwargs, account_intent, True, reconciled, False)
        helper_follows = watched_role == role and slot_followed
        if helper_follows:
            current = _slot_role_binding(role)
            if current and not _same_route_dest(current, (model, local)):
                out = apply_wait_rebind(kwargs, current, ignored_slot=reconciled)
                if reconciled: carry_excluded_pin(ctx_w, role, (out["model"], bool(out.get("use_local"))), out.get("model_account_override"), acting=is_acting_round_call(role), rebind=True)
                return out
        restore_none, follow = prev is None or bool(getattr(prev, "restore_none", False)), bool(kwargs.get("follow_settings_slot", True) and getattr(prev, "follow_settings", True))
        slot_dest_ok = True
        if watched_role.startswith("fallback:") and watched_role not in (ov_w or {}) and (not is_adopted_fallback(ctx_w, role, model, local) or _invalidated_fallback_exclusion(watched_role, _fallback_watch_row(watched_role), reconciled)):
            fb = fallback_slot_binding(watched_role)
            if not fb or not _same_route_dest(fb, (model, local)) or (reconciled and fb[2] != account_intent):
                if reconciled: carry_wait_exclusion(waiter, role, True, kwargs, account_intent, reconciled)
                raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role, cause=cause)
        elif reconciled or not follow or watched_role.startswith("fallback:"):
            slot_dest_ok = not slot_foreign_account(watched_role, model, local, any_dest=not follow or is_adopted_fallback(ctx_w, role, model, local))
        live = kept_route_binding(model, local, watched_role)[2:] if slot_dest_ok else ()
        chosen = live[0] if live else account_intent
        if reconciled: return finish_wait_retry(waiter, role, True, kwargs, chosen, slot_dest_ok and (not watched_role.startswith("fallback:") or not live), reconciled, False)
        remember_adopted_fallback_pin(ctx_w, role, (model, local), chosen); act_m = is_acting_round_call(role)
        if restore_none:
            if not follow or not slot_dest_ok:
                return {**kwargs, "model_account_override": settings_pin(chosen, (model, local, chosen), restore_none=True, follow_settings=follow, acting_pin=act_m)}
            if (helper_follows or (watched_role.startswith("fallback:") and not is_adopted_fallback(ctx_w, role, model, local))) and live:
                return {**kwargs, "model_account_override": settings_pin(live[0], (model, local, live[0]), restore_none=True, acting_pin=act_m)}
            return {**kwargs, "model_account_override": None} if prev is not None else kwargs
        if live: return {**kwargs, "model_account_override": settings_pin(live[0], (model, local, live[0]), restore_none=restore_none, follow_settings=follow, acting_pin=act_m)}
        if not slot_dest_ok: return {**kwargs, "model_account_override": settings_pin(account_intent, (model, local, account_intent), restore_none=restore_none, follow_settings=follow, acting_pin=act_m)}
        return {**kwargs, "model_account_override": None} if watched_role == role else verified_retry_kwargs(kwargs, account_intent, False, from_settings=True, role=role)


def unconfirmed_switch_state(waiter: Any, wait_id: str, role: str, unconfirmed: dict, ignored_slot: tuple,
                             current: Optional[dict] = None) -> tuple[dict, tuple, bool]:
    """Detect an unconfirmed saved wait-card switch from the canonical row and union it into ``ignored_slot``."""
    row = current
    if row is None:
        row, busy = _read_canonical_row(waiter, wait_id)
        if busy: return unconfirmed, ignored_slot, True
        if not row or not waiter._owns_wait(row) or row.get("state") != "waiting": return unconfirmed, ignored_slot, False
    owed = row.get("pending_action")
    if (not isinstance(owed, dict) or row.get("_mail_write_unconfirmed") != owed.get("request_id") or owed == unconfirmed): return unconfirmed, ignored_slot, False
    if current is None and not (owed.get("action") == "switch" and row.get("saved_request_id") == owed.get("request_id")): return unconfirmed, ignored_slot, False
    if owed.get("action") == "switch" and row.get("saved_request_id") == owed.get("request_id"):
        from ouroboros.model_slots import saved_model_role_binding
        new_slot = _tag_slot((role, *saved_model_role_binding(role, owed["model"], owed["use_local"], owed["credential_profile_id"]),
                              tuple(row.get("_saved_fallback_connection") or ()) or None), wait_key=(wait_id, str(owed.get("request_id") or "")) if wait_id else None)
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
            effective, busy = _effective_ignored_slot(waiter, wait_id, role, ignored_slot, from_settings=from_settings)
            if busy: return unconfirmed, ignored_slot, ()
            ad_kw = {"adopted": True} if is_adopted_fallback(getattr(waiter, "tool_context", None), role, model, use_local) else {}
            live = wait_poll_pin(watched_role, from_settings, model, use_local, given, account_intent, effective, **ad_kw)
            next_unconfirmed, next_ignored, busy1 = unconfirmed_switch_state(waiter, wait_id, role, unconfirmed, ignored_slot)
            next_effective, busy2 = _effective_ignored_slot(waiter, wait_id, role, next_ignored, from_settings=from_settings)
            if busy1 or busy2: return unconfirmed, ignored_slot, ()
            if next_unconfirmed == unconfirmed and next_ignored == ignored_slot and next_effective == effective:
                return unconfirmed, ignored_slot, live
            unconfirmed, ignored_slot = next_unconfirmed, next_ignored
            live = wait_poll_pin(watched_role, from_settings, model, use_local, given, account_intent, next_effective, **ad_kw)
    return unconfirmed, ignored_slot, live


def _fallback_entry_changed(watch_state: dict, ignored_slot: tuple) -> bool:
    if (fb_entry := watch_state.get("fallback_entry")) is None: return False
    from ouroboros.route_choice import _fallback_watch_state
    current_fb = _fallback_watch_state()
    return len(current_fb) != len(fb_entry) or any(
        (not same_route_binding(now[0], old[0]) or now[1] != old[1])
        and not (not same_route_binding(now[0], old[0]) and _fallback_row_excluded(f"fallback:{i}", now, ignored_slot))
        for i, (now, old) in enumerate(zip(current_fb, fb_entry)))


def wait_watch_with_save_guard(waiter: Any, wait_id: str, role: str, watch_state: dict, *,
                               ignored_slot: tuple = (), from_settings: bool = False) -> tuple[str, Any]:
    """Run ``wait_watch_change`` without pinning an outer Settings snapshot; guard rollback saves cleanly."""
    from ouroboros.route_choice import ROUTE_MOVED_WAKE, wait_watch_change
    effective, busy = watch_guard_slot(waiter, wait_id, role, ignored_slot, from_settings=from_settings)
    if busy: return "", None
    passive, rebind = wait_watch_change(waiter, watch_state, ignored_slot=effective)
    if passive == ROUTE_MOVED_WAKE:
        reconciled, busy = watch_guard_slot(waiter, wait_id, role, ignored_slot, from_settings=from_settings)
        if busy: return "", None
        if reconciled != effective: return wait_watch_change(waiter, watch_state, ignored_slot=reconciled)
    return passive, rebind


def confirm_catalog_retry(waiter: Any, wait_id: str, role: str, watch_state: dict, watched_role: str,
                          from_settings: bool, model: str, use_local: bool, live_pin: str, *,
                          account_intent: str = "", unconfirmed: dict | None = None,
                          ignored_slot: tuple = ()) -> tuple[str, Any, dict, tuple, bool]:
    """Reconcile canonical switch state and revalidate slot/fallback watches after catalog admission."""
    from ouroboros.model_slots import kept_route_binding
    from ouroboros.route_choice import (
        ROUTE_MOVED_WAKE, _followed_round_role, _helper_role_follows_settings, _slot_role_binding,
        following_moved, live_route_scope, route_settings_view,
    )

    unconfirmed = {} if unconfirmed is None else unconfirmed
    for attempt in range(2):
        with live_route_scope():
            route_settings_view()
            next_unconfirmed, next_ignored, busy1 = unconfirmed_switch_state(waiter, wait_id, role, unconfirmed, ignored_slot)
            if busy1: return "", None, unconfirmed, ignored_slot, False
            changed = next_unconfirmed != unconfirmed or next_ignored != ignored_slot
            unconfirmed, ignored_slot = next_unconfirmed, next_ignored
            if changed and attempt == 0: continue  # restart with a fresh Settings snapshot matching the new unconfirmed claim
            effective, busy2 = _effective_ignored_slot(waiter, wait_id, role, ignored_slot, from_settings=from_settings)
            if busy2: return "", None, unconfirmed, ignored_slot, False
            own_slot_watched = False
            if (slot_entry := watch_state.get("slot_entry")) is not None:
                slot_role, entry_binding = slot_entry
                round_wake, ctx = watch_state.get("round_wake"), getattr(waiter, "tool_context", None)
                eligible = (_followed_round_role(ctx) == slot_role if round_wake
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
            if not unapplied and watched_role.startswith("fallback:") and watched_role not in (getattr(waiter, "overrides", None) or {}) and (not is_adopted_fallback(getattr(waiter, "tool_context", None), role, model, bool(use_local)) or _invalidated_fallback_exclusion(watched_role, _fallback_watch_row(watched_role), effective)):
                fb = fallback_slot_binding(watched_role)
                if not fb or not _same_route_dest(fb, (str(model or ""), bool(use_local))) or (effective and fb[2] != account_intent):
                    return ROUTE_MOVED_WAKE, None, unconfirmed, ignored_slot, False
            follow_w = watch_state.get("follow_settings", True)
            foreign = not unapplied and (bool(effective) or not follow_w or watched_role.startswith("fallback:")) and slot_foreign_account(watched_role, model, bool(use_local), any_dest=not follow_w or is_adopted_fallback(getattr(waiter, "tool_context", None), role, model, bool(use_local)))
            kept_ignored = _filter_invalidated_exclusions(getattr(waiter, "tool_context", None), merge_exclusions(ignored_slot, () if (not from_settings and role in (getattr(waiter, "overrides", None) or {})) else carried_ignored_slot(getattr(waiter, "tool_context", None), role, acting=bool(watch_state.get("round_wake", is_acting_round_call(role))))), check_live=False)
            if not (from_settings or own_slot_watched):
                return "resource_available", None, unconfirmed, kept_ignored, unapplied
            now_pin = (account_intent,) if (unapplied or foreign) else kept_route_binding(model, use_local, watched_role)[2:]
            return ("resource_available", None, unconfirmed, kept_ignored, unapplied) if now_pin == (live_pin,) else ("", None, unconfirmed, ignored_slot, False)
    return "", None, unconfirmed, ignored_slot, False
def deferred_retry_account(task: dict, context_fit_plan: Any, waiter: Any, resumed: dict,
                           slot: Any, llm: Any, model: str, local: bool, role: str, recovery: Any, *, choice: dict | None = None) -> Optional[str]:
    """Resolve the deferred retry's checked account in one Settings snapshot, preserving exclusions and provenance."""
    from ouroboros.failure_classification import unheld_account; from ouroboros.model_slots import prepared_model_binding
    from ouroboros.model_wait import ModelWaitInterrupted; from ouroboros.route_choice import ROUTE_MOVED_WAKE, live_route_scope
    from ouroboros.supervisor_route import supervisor_binding
    overridden = role in (getattr(waiter, "overrides", None) or {})
    _record_recovery_scope(slot, getattr(recovery, "usage", None), getattr(recovery, "round_idx", None))
    cognitive, sup_role = supervisor_binding(task)
    inherited = bool(not overridden and role == sup_role and (cognitive or {}).get("follows_role"))
    with live_route_scope():
        if not overridden: _reconcile_staged_unsettled(slot, waiter=waiter)
        resumed_pin = resumed.get("model_account_override")
        is_verified = bool(getattr(resumed_pin, "verified_retry", False))
        resumed_ignored = merge_exclusions(getattr(resumed_pin, "ignored_slot", ()), () if overridden else carried_ignored_slot(slot, role, reconcile=False))
        resumed_pin_eff = (settings_pin(str(resumed_pin), getattr(resumed_pin, "settings_binding", None), verified_retry=is_verified, restore_none=bool(getattr(resumed_pin, "restore_none", False)), ignored_slot=resumed_ignored, follow_settings=getattr(resumed_pin, "follow_settings", True), acting_pin=getattr(resumed_pin, "acting_pin", True))
                           if resumed_pin is not None and _slots_differ(resumed_ignored, getattr(resumed_pin, "ignored_slot", ())) else resumed_pin)
        pin_ok = resumed_pin_eff is not None and not pin_is_excluded(role, (model, bool(local)), resumed_pin_eff, resumed_ignored)
        excluded_now = bool(resumed_ignored and getattr(resumed_pin, "settings_binding", None) is not None and _ignored_switch_stands(_exclusion_role(resumed_ignored, role), resumed_ignored))
        if inherited and (is_verified or excluded_now or resumed_ignored):
            if verified_retry_stands(resumed, role) or excluded_now: account = resumed_pin_eff if pin_ok else None
            elif followed_route_moved(slot, llm, ignored_slot=resumed_ignored, reconcile=False):
                if resumed_ignored and pin_ok: carry_excluded_pin(slot, role, (model, local), resumed_pin_eff)
                raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
            elif slot_foreign_account(_exclusion_role(resumed_ignored, role), model, bool(local)):
                if not pin_ok: raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                account = resumed_pin_eff
            else:
                account, ok = task_binding_or_fallback(task, context_fit_plan=context_fit_plan, overrides=waiter.overrides, send_route=(model, local), fallback=resumed_pin_eff if pin_ok else None)
                if not ok:
                    if not pin_ok: raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                    return resumed_pin_eff
        else:
            _, account = prepared_model_binding(task, context_fit_plan=context_fit_plan, overrides=waiter.overrides, send_route=(model, local))
            if account is None and (is_verified or excluded_now or resumed_ignored):
                if verified_retry_stands(resumed, role) or excluded_now: account = resumed_pin_eff if pin_ok else None
                elif (role.startswith("fallback:") and is_verified) or followed_route_moved(slot, llm, ignored_slot=resumed_ignored, reconcile=False):
                    if resumed_ignored and pin_ok: carry_excluded_pin(slot, role, (model, local), resumed_pin_eff)
                    raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                else:
                    if role.startswith("fallback:") and not overridden:
                        check_fallback_slot(slot, role, role, model, bool(local), overrides=waiter.overrides, ignored=resumed_ignored, pin=resumed_pin_eff, exact_binding=getattr(resumed_pin, "settings_binding", None), allow_excluded=False)
                    if slot_foreign_account(_exclusion_role(resumed_ignored, role), model, bool(local), any_dest=is_adopted_fallback(slot, role, model, bool(local))):
                        if pin_ok: account = resumed_pin_eff
                        elif (a_pin := adopted_fallback_pin(slot, role, (model, bool(local)))) is not None and not pin_is_excluded(role, (model, bool(local)), a_pin, resumed_ignored): account = settings_pin(a_pin, (model, bool(local), a_pin), restore_none=True, ignored_slot=resumed_ignored)
            elif account is None and not overridden and role.startswith("fallback:"):
                fb_slot = check_fallback_slot(slot, role, role, model, bool(local), overrides=waiter.overrides, ignored=resumed_ignored, pin=resumed_pin_eff)
                if fb_slot is not None: account = settings_pin(fb_slot[2], fb_slot, restore_none=True, ignored_slot=resumed_ignored)
                elif slot_foreign_account(role, model, bool(local), any_dest=is_adopted_fallback(slot, role, model, bool(local))):
                    keep = resumed_pin_eff if pin_ok else adopted_fallback_pin(slot, role, (model, bool(local)))
                    if keep is not None and not pin_is_excluded(role, (model, bool(local)), keep, resumed_ignored): account = keep if getattr(keep, "settings_binding", None) is not None else settings_pin(str(keep), (model, bool(local), str(keep)), restore_none=True, acting_pin=True)
        checked_pin = unheld_account(slot, role, (model, local), account, recovery, carry_pin=resumed_pin_eff if pin_ok else None, choice=choice)
        if account is None and not overridden and checked_pin is not None and live_slot_unusable(slot, role, (model, bool(local), str(checked_pin)), reconcile=False): raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
        if checked_pin is not None and not overridden: remember_adopted_fallback_pin(slot, role, (model, bool(local)), str(checked_pin))
        if account is not resumed_pin_eff and (account is None or inherited) and (is_verified or resumed_ignored):
            if checked_pin is None:
                if not pin_ok: raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                return resumed_pin_eff
            if getattr(resumed_pin, "settings_binding", None) is not None:
                out_pin = settings_pin(checked_pin, (model, bool(local), checked_pin), restore_none=bool(getattr(resumed_pin, "restore_none", False)), ignored_slot=resumed_ignored)
                if resumed_ignored: carry_excluded_pin(slot, role, (model, local), out_pin)
                return out_pin
        return checked_pin
def followed_route_moved(ctx: Any, llm: Any = None, *, fallback_route: tuple[str, bool] | None = None,
                         ignored_slot: tuple = (), reconcile: bool = True) -> bool:
    from ouroboros.route_choice import following_moved, following_route, follows
    if isinstance(ptf := getattr(ctx, "_primary_trial_follows", None), tuple) and len(ptf) == 2 and ptf[0]:
        from ouroboros.compatible_profiles import route_choice_excluded
        if (ignored_slot and _ignored_switch_stands(ptf[0], ignored_slot)) or route_choice_excluded(ctx, ptf[0], reconcile=reconcile): return False
        return not _same_route_dest(following_route(ptf[0], llm if callable(getattr(llm, "default_model", None)) else None), ptf[1])
    if not (followed := follows(getattr(ctx, "route_choice", None))): return False
    if ignored_slot and _ignored_switch_stands(followed, ignored_slot): return False
    current = following_route(followed, llm if callable(getattr(llm, "default_model", None)) else None)
    return (following_moved(ctx, current, reconcile=reconcile)
            or (fallback_route is not None and not getattr(ctx, "active_model", "")
                and not getattr(ctx, "_route_binding", None) and not _same_route_dest(current, fallback_route)))
def continuation_probe_binding(ctx: Any, model: str, use_local: bool, llm: Any = None) -> tuple:
    from ouroboros import failure_classification, loop_transport; from ouroboros.route_choice import live_route_scope
    with _reconcile_lock(ctx), live_route_scope():
        if followed_route_moved(ctx, llm, fallback_route=(str(model or ""), bool(use_local)), ignored_slot=carried_ignored_slot(ctx), reconcile=False): return ()
        return failure_classification.live_retry_binding(loop_transport._acting_binding(ctx, model, use_local=use_local, reconcile=False))
