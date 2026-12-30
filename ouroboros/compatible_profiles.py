"""The named OpenAI-compatible profiles and their shared key-to-endpoint binding."""
from __future__ import annotations
from collections.abc import Mapping
import contextlib, contextvars, copy, pathlib, threading, uuid
from typing import Any, Optional
from ouroboros import hopscotch, kimi_code, kimi_payg, qwencloud

KIND = "openai-compatible"
# Fixed gateway profiles share the same key binding and use a model the owner selects for Test.
# Xindu's supplied configuration (2026-12-30, not live-probed): confirm the example against the key's
# authenticated /models catalog if it changes. An unlisted example is never selected automatically.
GATEWAYS = {
    hopscotch.PROFILE: ("Hopscotch", hopscotch.BASE_URL, hopscotch.ZAI_MODELS[0]),
    "xindu": ("Xindu", "https://xindu.xyz/v1", "gpt-6.3-astra"),
}
_ADDRESSES = {qwencloud.PROFILE: qwencloud.qwencloud_address, kimi_code.PROFILE: kimi_code.kimi_code_address,
              kimi_payg.PROFILE: kimi_payg.kimi_payg_address}
_ADDRESS_ERRORS = {qwencloud.PROFILE: qwencloud.invalid_address_message(),
                   kimi_code.PROFILE: f"Kimi Code needs its membership Base URL, {kimi_code.BASE_URL}",
                   kimi_payg.PROFILE: f"Kimi Open Platform needs its pay-as-you-go Base URL, {kimi_payg.BASE_URL}"}
for _profile, (_label, _url, _) in GATEWAYS.items():
    _ADDRESSES[_profile] = lambda value, url=_url: url if isinstance(value, str) and value.strip() == url else ""
    _ADDRESS_ERRORS[_profile] = f"{_label} needs its own Base URL, {_url}"


def profile_error(word: object) -> str: return "" if isinstance(word, str) and (not word.strip() or word.strip().lower() in _ADDRESSES) else f"profile must be {', '.join(_ADDRESSES)}"
def profile_of(row: Mapping | None) -> str: return (name if (name := str(row.get("profile") or "").strip().lower()) in _ADDRESSES else "") if row and str(row.get("kind") or row.get("provider") or "").strip() == KIND else ""
def profile_address(profile: str, base_url: object) -> str: return _ADDRESSES[profile](base_url)
def endpoint_refusal(profile: str) -> str: return f"not_a_{profile.replace('-', '_')}_endpoint"
def row_error(row: Mapping) -> str: return error if (error := profile_error(row.get("profile", ""))) else (_ADDRESS_ERRORS[p] if ((p := profile_of(row)) and not profile_address(p, row.get("base_url"))) else "")
def canonical_row(row: Mapping) -> dict: return {**row, "profile": p, "base_url": profile_address(p, row.get("base_url"))} if (p := profile_of(row)) else {k: v for k, v in row.items() if k != "profile"}
def key_move_profile(before: Mapping | None, after: Mapping | None) -> str:
    old, new = profile_of(before), profile_of(after)
    if old != new or not old: return old or new
    return old if (address := profile_address(new, after.get("base_url"))) and address != profile_address(old, before.get("base_url")) else ""
def target_profile(provider: str, get, connection: str) -> dict:
    if not (profile := profile_of({"kind": provider, "profile": get("profile", "")}) if connection else ""): return {}
    if not (url := get("base_url", "")) or profile_address(profile, url) != url:
        from ouroboros.llm_attempt import ConnectionUnavailable
        raise ConnectionUnavailable(f"{KIND}@{connection}", endpoint_refusal(profile))
    target = {"profile": profile, "follow_redirects": False}
    if profile == kimi_code.PROFILE:
        from ouroboros.net_transport import ouroboros_client_headers
        target.update(default_headers=ouroboros_client_headers())
    return target
# --- Subscription pin provenance and per-role exclusion ownership (shared across D01/D02/D03/D09/D12) ---
class _SettingsBindingPin(str):
    __slots__ = ("settings_binding", "verified_retry", "restore_none", "ignored_slot", "unresolved_hold", "unsettled_provisional", "follow_settings", "acting_pin", "incompatible_reason", "admitted_repair")
    def __new__(cls, pin: str, binding: tuple[str, bool, str] | None, verified_retry: bool = False, restore_none: bool = False, ignored_slot: tuple = (), unresolved_hold: bool = False, unsettled_provisional: bool = False, follow_settings: bool = True, acting_pin: bool | None = None, incompatible_reason: str = "", admitted_repair: bool = False):
        obj = super().__new__(cls, str(pin or ""))
        obj.settings_binding = (str(binding[0] or ""), bool(binding[1]), str(binding[2] or "")) if binding is not None else None
        obj.verified_retry, obj.restore_none, obj.ignored_slot = bool(verified_retry), bool(restore_none), (ignored_slot if isinstance(ignored_slot, _ExclusionSlot) else tuple(ignored_slot or ()))
        obj.unresolved_hold, obj.unsettled_provisional, obj.follow_settings, obj.acting_pin, obj.incompatible_reason, obj.admitted_repair = bool(unresolved_hold), bool(unsettled_provisional), bool(follow_settings), acting_pin, str(incompatible_reason or ""), bool(admitted_repair)
        return obj
    def __deepcopy__(self, _memo): return self
def settings_pin(pin: Optional[str], binding: tuple[str, bool, str] | None, *, verified_retry: bool = False, restore_none: bool = False, ignored_slot: tuple = (), unresolved_hold: bool = False, unsettled_provisional: bool = False, follow_settings: bool = True, acting_pin: bool | None = None, incompatible_reason: str = "", admitted_repair: bool = False) -> Optional[str]:
    return None if pin is None else _SettingsBindingPin(str(pin), binding, verified_retry, restore_none, ignored_slot, unresolved_hold, unsettled_provisional, follow_settings, acting_pin, incompatible_reason, admitted_repair)
def _rewrap_pin(pin: Any, ignored_slot: tuple, *, acting: Any = None, verified: Any = None, binding: Any = None, follow: Any = None) -> Any:
    return settings_pin(str(pin or ""), getattr(pin, "settings_binding", None) if binding is None else binding, verified_retry=bool(getattr(pin, "verified_retry", False)) if verified is None else bool(verified), restore_none=bool(getattr(pin, "restore_none", False)), ignored_slot=ignored_slot, unsettled_provisional=bool(getattr(pin, "unsettled_provisional", False)), follow_settings=getattr(pin, "follow_settings", True) if follow is None else bool(follow), acting_pin=getattr(pin, "acting_pin", None) if acting is None else acting, incompatible_reason=str(getattr(pin, "incompatible_reason", "") or ""), admitted_repair=bool(getattr(pin, "admitted_repair", False)))
class _ExclusionSlot(tuple):
    def __new__(cls, items: tuple, wait_key: tuple[str, str] | None = None, origin_gen: int = 0):
        obj = super().__new__(cls, items)
        obj.wait_key = (str(wait_key[0]), str(wait_key[1])) if (wait_key and wait_key[0]) else None
        obj.origin_gen = int(origin_gen or 0)
        return obj
    def __deepcopy__(self, _memo): return self
def _tag_slot(slot: tuple, *, wait_key: tuple[str, str] | None = None, origin_gen: int | None = None) -> tuple:
    wk = getattr(slot, "wait_key", None); eff_wk = wk if wk is not None else ((str(wait_key[0]), str(wait_key[1])) if (wait_key and wait_key[0]) else None)
    eff_gen = int(getattr(slot, "origin_gen", 0) or 0) if origin_gen is None else int(origin_gen)
    return slot if (isinstance(slot, _ExclusionSlot) and slot.wait_key == eff_wk and slot.origin_gen == eff_gen) else _ExclusionSlot(tuple(slot), wait_key=eff_wk, origin_gen=eff_gen)
def _stamp_slot_gen(slots: tuple, gen: int) -> tuple:
    return merge_exclusions(*(_tag_slot(s, origin_gen=gen) if not int(getattr(s, "origin_gen", 0) or 0) else s for s in exclusion_slots(slots)))
def _slots_differ(a: tuple, b: tuple) -> bool:
    return tuple((tuple(s), getattr(s, "wait_key", None), int(getattr(s, "origin_gen", 0) or 0)) for s in exclusion_slots(a)) != tuple((tuple(s), getattr(s, "wait_key", None), int(getattr(s, "origin_gen", 0) or 0)) for s in exclusion_slots(b))
def _same_route_dest(a: tuple, b: tuple) -> bool:
    if len(a) < 2 or len(b) < 2: return not a and not b
    from ouroboros.failure_classification import retry_route
    return bool(a[1]) == bool(b[1]) and retry_route(a[0], bool(a[1])) == retry_route(b[0], bool(b[1]))
def same_route_binding(a: tuple, b: tuple) -> bool: return (not a and not b) if (not a or not b) else (_same_route_dest(a, b) and str(a[2]) == str(b[2]))
def _as_slot(item: tuple) -> tuple: return item if isinstance(item, _ExclusionSlot) else tuple(item)
def exclusion_slots(ignored_slot: tuple) -> tuple[tuple, ...]: return () if not ignored_slot else ((_as_slot(ignored_slot),) if isinstance(ignored_slot[0], str) else tuple(_as_slot(item) for item in ignored_slot if item and isinstance(item[0], str)))
def _base_excl_key(slot: tuple) -> tuple:
    from ouroboros.failure_classification import retry_route
    return (str(slot[0]), bool(slot[2]), retry_route(slot[1], bool(slot[2])), str(slot[3]))
def merge_exclusions(*items: tuple) -> tuple:
    slots = [s for raw in items for s in exclusion_slots(raw) if len(s) >= 4]
    wit_wk = {(_base_excl_key(s), getattr(s, "wait_key", None)) for s in slots if len(s) == 5 and s[4] is not None and getattr(s, "wait_key", None) is not None}
    wit_any = {_base_excl_key(s) for s in slots if len(s) == 5 and s[4] is not None}
    out, by_key, by_ek = [], {}, {}
    for s in slots:
        bk, wk = _base_excl_key(s), getattr(s, "wait_key", None)
        if (len(s) < 5 or s[4] is None) and ((wk is not None and (bk, wk) in wit_wk) or (wk is None and bk in wit_any)): continue
        ek = (*bk, tuple(s[4]) if len(s) == 5 and s[4] is not None else None); key = (*ek, wk)
        if wk is None and ek in by_ek and (*ek, None) not in by_key and not int(getattr(s, "origin_gen", 0) or 0): continue
        if wk is not None and (*ek, None) in by_key and not int(getattr(out[by_key[(*ek, None)]], "origin_gen", 0) or 0):
            idx = by_key.pop((*ek, None)); out[idx] = s; by_key[key] = idx; continue
        if key not in by_key: by_key[key] = len(out); by_ek.setdefault(ek, len(out)); out.append(s)
        elif int(getattr(s, "origin_gen", 0) or 0) > int(getattr(out[by_key[key]], "origin_gen", 0) or 0): out[by_key[key]] = s
    return () if not out else (out[0] if len(out) == 1 else tuple(out))
def _exclusion_key(slot: tuple) -> tuple: return (*_base_excl_key(slot), tuple(slot[4]) if len(slot) == 5 and slot[4] is not None else None)
def _pruned_map(ctx: Any) -> dict[tuple, tuple[tuple, int]]:
    if ctx is None: return {}
    cur = getattr(ctx, "_pruned_fallback_exclusions", None)
    if isinstance(cur, dict): return cur
    pmap = {_exclusion_key(s): (s, 1) for s in exclusion_slots(cur or ())}
    ctx._pruned_fallback_exclusions = pmap
    return pmap
def _record_pruned_exclusions(ctx: Any, removed: tuple, *, prune_gen: int | None = None) -> None:
    if ctx is None or not (items := exclusion_slots(removed)): return
    with _reconcile_lock(ctx):
        pmap = _pruned_map(ctx)
        wkeys = ctx._pruned_wait_keys if isinstance(getattr(ctx, "_pruned_wait_keys", None), set) else setattr(ctx, "_pruned_wait_keys", set()) or ctx._pruned_wait_keys
        pg = int(prune_gen) if prune_gen is not None else (getattr(ctx, "_carried_gen", 0) + 1)
        if pg > getattr(ctx, "_carried_gen", 0): ctx._carried_gen = pg
        for s in items:
            ek = _exclusion_key(s); pmap[ek] = (s, max(pg, pmap[ek][1]) if ek in pmap else pg)
            if (wk := getattr(s, "wait_key", None)) is not None: wkeys.add((wk, _base_excl_key(s)))
def _filter_invalidated_exclusions(ctx: Any, slots: tuple, *, fb_rows: Any = None, check_live: bool = True) -> tuple:
    if not (items := exclusion_slots(slots)): return ()
    with (_reconcile_lock(ctx) if ctx is not None else contextlib.nullcontext()):
        pmap = dict(_pruned_map(ctx)) if ctx is not None else {}
        wkeys = set(getattr(ctx, "_pruned_wait_keys", None) or ()) if ctx is not None else set()
        wit_base: dict[tuple, int] = {}
        for ps, pg in pmap.values():
            if len(ps) >= 5 and ps[4] is not None: bk = _base_excl_key(ps); wit_base[bk] = max(wit_base.get(bk, 0), pg)
        def _suppressed(s: tuple) -> bool:
            if (wk := getattr(s, "wait_key", None)) is not None: return (wk, _base_excl_key(s)) in wkeys
            ek = _exclusion_key(s)
            pg = pmap[ek][1] if ek in pmap else (wit_base.get(_base_excl_key(s), 0) if (len(s) < 5 or s[4] is None) else 0)
            return bool(pg) and int(getattr(s, "origin_gen", 0) or 0) <= pg
        kept = [s for s in items if not _suppressed(s)]
        if check_live and any(len(s) >= 5 and str(s[0]).startswith("fallback:") for s in kept):
            from ouroboros.llm_route_options import _drop_invalidated_fallback_exclusions, _fallback_watch_row
            from ouroboros.route_choice import _fallback_watch_state, live_route_scope
            if fb_rows is None:
                with live_route_scope(): fb_rows = _fallback_watch_state()
            after = merge_exclusions(*kept)
            for fb_role in {s[0] for s in kept if len(s) >= 5 and str(s[0]).startswith("fallback:")}:
                after = _drop_invalidated_fallback_exclusions(fb_role, _fallback_watch_row(fb_role, fb_rows), after)
            after_set = {(_exclusion_key(s), getattr(s, "wait_key", None)) for s in exclusion_slots(after)}
            if dropped := tuple(s for s in kept if (_exclusion_key(s), getattr(s, "wait_key", None)) not in after_set): _record_pruned_exclusions(ctx, merge_exclusions(*dropped))
            return after
        return merge_exclusions(*kept)
def _scrub_carried_invalidations(ctx: Any) -> None:
    if ctx is None: return
    with _reconcile_lock(ctx):
        table, ex_map = getattr(ctx, "_carried_excluded_pins", None), getattr(ctx, "_carried_role_exclusions", None)
        t_items, e_items = (list(table.items()) if isinstance(table, dict) else []), (list(ex_map.items()) if isinstance(ex_map, dict) else [])
        needs_live = any(len(s) >= 5 and str(s[0]).startswith("fallback:") for _, (_, p) in t_items for s in exclusion_slots(getattr(p, "ignored_slot", ()))) or any(len(s) >= 5 and str(s[0]).startswith("fallback:") for _, v in e_items for s in exclusion_slots(v))
        if not _pruned_map(ctx) and not getattr(ctx, "_pruned_wait_keys", None) and not needs_live: return
        fb_rows = None
        if needs_live:
            from ouroboros.route_choice import _fallback_watch_state, live_route_scope
            with live_route_scope(): fb_rows = _fallback_watch_state()
        kgen, smeta = (getattr(ctx, "_carried_key_gen", None) or {}), (getattr(ctx, "_helper_slot_meta", None) or {})
        def _drop_meta(k: str, old_s: tuple, new_s: tuple) -> None:
            nk = {_exclusion_key(s) for s in exclusion_slots(new_s)}
            for ek in (_exclusion_key(s) for s in exclusion_slots(old_s)):
                if ek not in nk: smeta.pop((k, ek), None)
        for k, (er, ep) in t_items:
            if (new_ig := _filter_invalidated_exclusions(ctx, old_ig := getattr(ep, "ignored_slot", ()), fb_rows=fb_rows)) != old_ig:
                _drop_meta(k, old_ig, new_ig)
                if new_ig: table[k] = (er, _rewrap_pin(ep, new_ig, acting=getattr(ep, "acting_pin", not str(k).startswith("helper:"))))
                else: table.pop(k, None); kgen.pop(k, None)
        for k, old_ex in e_items:
            if (new_ex := _filter_invalidated_exclusions(ctx, old_ex, fb_rows=fb_rows)) != old_ex:
                _drop_meta(k, old_ex, new_ex)
                if new_ex: ex_map[k] = new_ex
                else: ex_map.pop(k, None); kgen.pop(k, None)
def _effective_followed_role(ctx: Any, role: str, target_role: str, *, acting: bool = True) -> str:
    if target_role.startswith("fallback:") or not acting: return target_role
    from ouroboros.route_choice import _HELPER_SLOT_ROLES, follows
    ptf = getattr(ctx, "_primary_trial_follows", None)
    followed = str(ptf[0]) if (isinstance(ptf, tuple) and ptf and ptf[0]) else follows(getattr(ctx, "route_choice", None))
    if role in _HELPER_SLOT_ROLES or role == "heavy": return followed if followed == role else target_role
    if followed: return followed
    if ctx is not None:
        from ouroboros.supervisor_route import supervisor_binding
        cog, sup_r = supervisor_binding({"task_metadata": getattr(ctx, "task_metadata", {}) or {}})
        if role == sup_r and (fr := str((cog or {}).get("follows_role") or "")): return fr
    return target_role
def _has_staged_unsettled_wait(ctx: Any, role: str, *, waiter: Any = None) -> bool:
    if ctx is None or not role: return False
    w = waiter if waiter is not None else _reconcile_waiter(ctx)
    with _reconcile_lock(w if w is not None else ctx):
        return any(isinstance(it, Mapping) and it.get("from_settings") and not it.get("_consumed") and bool(it.get("round_wake", True)) and str(it.get("role") or "") == role for b in (getattr(w, "_unsettled_wait_exits", None), getattr(ctx, "_unsettled_wait_exits", None)) if isinstance(b, Mapping) for it in list(b.values()))
def _has_unsettled_wait(ctx: Any, role: str, *, waiter: Any = None) -> bool:
    if ctx is None or not role: return False
    from ouroboros import custody_owed
    w, owed = (waiter if waiter is not None else _reconcile_waiter(ctx)), set(custody_owed.labels())
    with _reconcile_lock(w if w is not None else ctx):
        lw, st = (getattr(w, "waits", None) or {}), (getattr(w, "_settling_wait_ids", None) or ())
        return any(isinstance(it, Mapping) and it.get("from_settings") and not it.get("_consumed") and bool(it.get("round_wake", True)) and str(it.get("role") or "") == role and (not it.get("_restored") or f"model_wait_exit:{(wid := str(it.get('wait_id') or ''))}" in owed or wid in st or (isinstance(lw.get(wid), Mapping) and lw[wid].get("state") == "waiting")) for b in (getattr(w, "_unsettled_wait_exits", None), getattr(ctx, "_unsettled_wait_exits", None)) if isinstance(b, Mapping) for it in list(b.values()))
def _plan_pin_bound(plan: Any) -> bool:
    return bool(getattr(plan, "account_pin_bound", True) or getattr(plan, "account_pin", "") or getattr(plan, "account_pin_unverified", False) or getattr(plan, "account_pin_provisional", False))
def _fitted_plan_pin(ctx: Any, role: str, route: tuple[str, bool]) -> str | None:
    if ctx is None or route[1] or (plan := getattr(ctx, "context_fit_plan", None)) is None: return None
    if not hasattr(plan, "account_pin") or plan.account_pin is None or not _plan_pin_bound(plan) or getattr(plan, "account_pin_unverified", False): return None
    if (getattr(plan, "model", "") and not _same_route_dest((plan.model, False), route)) or (getattr(plan, "model_role", "") and plan.model_role != role): return None
    from ouroboros.provider_models import provider_for_model
    if str(getattr(plan, "provider", "") or "") != "claudexor" and (getattr(plan, "provider", "") or provider_for_model(str(route[0] or ""), use_local=False) != "claudexor"): return None
    return str(plan.account_pin)
def _plan_pin_matches(plan: Any, pin: str | None) -> bool:
    if plan is None or pin is None or not hasattr(plan, "account_pin") or plan.account_pin is None or not _plan_pin_bound(plan): return True
    fit_pin = str(plan.account_pin)
    return pin == fit_pin or (not fit_pin and bool(pin) and str((getattr(plan, "model_route", None) or {}).get("credentialProfileId") or "") == pin)
def _plan_is_unverified(ctx: Any, role: str, route: tuple[str, bool]) -> bool:
    if ctx is None or route[1] or (plan := getattr(ctx, "context_fit_plan", None)) is None: return False
    if not (getattr(plan, "account_pin_unverified", False) or (getattr(plan, "account_pin_provisional", False) and (is_acting_forced_call() or not str(getattr(plan, "account_pin", "") or "")))): return False
    if (getattr(plan, "model", "") and not _same_route_dest((plan.model, False), route)) or (getattr(plan, "model_role", "") and plan.model_role != role): return False
    from ouroboros.provider_models import provider_for_model
    return str(getattr(plan, "provider", "") or "") == "claudexor" or (not getattr(plan, "provider", "") and provider_for_model(str(route[0] or ""), use_local=False) == "claudexor")
def guard_provisional_plan(waiter: Any, role: str, route: tuple[str, bool], pin: Any, *, round_wake: bool | None = None) -> None:
    if waiter is None or _override_matches(waiter, role, route, pin): return
    if not (is_acting_round_call(role, round_wake=round_wake) or getattr(pin, "acting_pin", None) is True): return
    if _plan_is_unverified(ctx := getattr(waiter, "tool_context", None), role, route):
        if ctx is not None: ctx._account_fit_drifted = True
        from ouroboros.model_wait import ModelWaitInterrupted; from ouroboros.route_choice import ROUTE_MOVED_WAKE
        raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
def fallback_slot_binding(role: str) -> tuple:
    if not role.startswith("fallback:") or not (idx := role.partition(":")[2]).isdigit(): return ()
    from ouroboros.route_choice import _fallback_watch_state
    return fb[int(idx)][0] if int(idx) < len(fb := _fallback_watch_state()) else ()
def _is_acting_adopted_fallback(ctx: Any, role: str, model: str, use_local: bool) -> bool:
    if ctx is None or not role.startswith("fallback:"): return False
    rc = getattr(ctx, "route_choice", None)
    if not (isinstance(rc, Mapping) and rc.get("kind") == "explicit" and (src := rc.get("source")) in ("fallback", "switch_model", "wait_card")): return False
    if not _same_route_dest((getattr(ctx, "active_model", ""), bool(getattr(ctx, "active_use_local", False))), (str(model or ""), bool(use_local))): return False
    adopted = getattr(ctx, "_lead_role", None) or getattr(ctx, "_restored_context_model_role", None) or getattr(getattr(ctx, "context_fit_plan", None), "model_role", None) or (getattr(ctx, "task_metadata", None) or {}).get("model_role")
    if src == "switch_model":
        from ouroboros.provider_models import provider_for_model
        return (not adopted or adopted == role) and provider_for_model(str(model or ""), use_local=bool(use_local)) != "claudexor"
    return adopted == role
def is_adopted_fallback(ctx: Any, role: str, model: str, use_local: bool) -> bool: return not getattr(ctx, "_in_fallback_trial", False) and _is_acting_adopted_fallback(ctx, role, model, use_local)
def remember_adopted_fallback_pin(ctx: Any, role: str, route: tuple, pin: Optional[str]) -> None:
    if ctx is None or pin is None or not _is_acting_adopted_fallback(ctx, role, str(route[0] or ""), bool(route[1])): return
    if role in (getattr(ctx, "_unsettled_busy_entries", None) or {}) or pin_is_excluded(role, route, pin, carried_ignored_slot(ctx, role, reconcile=False)): return
    if (fit := _fitted_plan_pin(ctx, role, (str(route[0] or ""), bool(route[1])))) is not None and str(pin) != fit: return
    ctx._adopted_fallback_pin = (role, (str(route[0] or ""), bool(route[1])), str(pin))
def adopted_fallback_pin(ctx: Any, role: str, route: tuple, *, allow_trial: bool = False) -> Optional[str]:
    model, local = str(route[0] or ""), bool(route[1])
    if not (_is_acting_adopted_fallback(ctx, role, model, local) if allow_trial else is_adopted_fallback(ctx, role, model, local)): return None
    stored, cand = getattr(ctx, "_adopted_fallback_pin", None), None
    if isinstance(stored, tuple) and len(stored) == 3 and stored[0] == role and _same_route_dest(stored[1], route): cand = str(stored[2])
    elif (plan := getattr(ctx, "context_fit_plan", None)) is not None and not getattr(plan, "account_pin_unverified", False) and not getattr(plan, "account_pin_provisional", False) and getattr(plan, "model_role", "") == role and hasattr(plan, "account_pin") and plan.account_pin is not None and (not getattr(plan, "model", "") or _same_route_dest((plan.model, bool(getattr(ctx, "active_use_local", False))), route)):
        cand = str(plan.account_pin)
    return None if (cand is None or pin_is_excluded(role, route, cand, carried_ignored_slot(ctx, role, reconcile=False))) else cand
def _exclusion_role(ignored_slot: tuple, default_role: str) -> str: return (slots[0][0] if (slots := exclusion_slots(ignored_slot)) else default_role) or default_role
def slot_is_excluded(slot_role: str, current: tuple, ignored_slot: tuple) -> bool: return bool(current) and any(item[0] == slot_role and same_route_binding(current, item[1:4]) for item in exclusion_slots(ignored_slot))
def _one_ignored_switch_stands(watched_role: str, item: tuple) -> bool:
    if not item or item[0] != watched_role: return False
    if watched_role.startswith("fallback:"):
        from ouroboros.route_choice import _fallback_watch_state
        idx, fb = int(watched_role.split(":", 1)[1]), _fallback_watch_state()
        if idx >= len(fb) or not (_same_route_dest(fb[idx][0], item[1:3]) and fb[idx][0][2] == item[3]): return False
        return True if len(item) < 5 else (fb[idx][1] == item[4] or (fb[idx][1] is not None and item[4] == ("", fb[idx][1][1])))
    from ouroboros.route_choice import _slot_role_binding
    live = _slot_role_binding(watched_role)
    return bool(live) and _same_route_dest(live, item[1:3]) and live[2] == item[3]
def _ignored_switch_stands(watched_role: str, ignored_slot: tuple) -> bool:
    return any(_one_ignored_switch_stands(watched_role, item) for item in exclusion_slots(ignored_slot))
def exclusion_stands(pin: Any, role: str) -> bool:
    if not (slots := exclusion_slots(getattr(pin, "ignored_slot", ()))): return False
    from ouroboros.route_choice import live_route_scope
    with live_route_scope(): return any(_one_ignored_switch_stands(item[0] or role, item) for item in slots)
_ACTING_FORCED_CALL: contextvars.ContextVar[tuple[bool, bool, Any]] = contextvars.ContextVar("acting_forced_call", default=(False, False, None))
@contextlib.contextmanager
def acting_forced_call_scope(*, defer_clear: bool = False, ctx: Any = None):
    _outer_forced, outer_defer, outer_ctx = _ACTING_FORCED_CALL.get()
    token = _ACTING_FORCED_CALL.set((True, bool(defer_clear or outer_defer), ctx if ctx is not None else outer_ctx))
    try: yield
    finally: _ACTING_FORCED_CALL.reset(token)
_RLOCK_TYPE = type(threading.RLock())
_RECONCILE_LOCK_GUARD = threading.Lock()
def _reconcile_waiter(obj: Any) -> Any:
    if isinstance(getattr(obj, "lock", None), _RLOCK_TYPE): return obj
    if (w := getattr(obj, "model_wait_context", None)) is not None: return w
    if callable(ref := getattr(obj, "_owning_model_wait", None)) and (ow := ref()) is not None and getattr(ow, "tool_context", None) is obj: return ow
    from ouroboros.model_wait import current_model_wait
    return cw if ((cw := current_model_wait()) is not None and getattr(cw, "tool_context", None) is obj) else None
def _reconcile_lock(obj: Any) -> threading.RLock:
    target = _reconcile_waiter(obj) or obj
    if isinstance(lock := getattr(target, "lock", None), _RLOCK_TYPE): return lock
    if (lock := getattr(target, "_reconcile_lock", None)) is not None: return lock
    with _RECONCILE_LOCK_GUARD:
        if (lock := getattr(target, "_reconcile_lock", None)) is None: lock = target._reconcile_lock = threading.RLock()
        return lock
def _record_recovery_scope(ctx: Any, usage: Any, round_idx: Any) -> None:
    if ctx is not None and isinstance(usage, dict) and round_idx is not None: ctx._active_recovery_scope = (usage, round_idx)
def _pin_retry_after_held(ctx: Any, route: tuple, pin: str) -> bool:
    if ctx is None or getattr(ctx, "_late_report_ref", "") or not isinstance(scope := getattr(ctx, "_active_recovery_scope", None), tuple): return False
    from ouroboros.failure_classification import RecoveryRoutes
    return bool(RecoveryRoutes(scope[0], scope[1]).holds((str(route[0] or ""), bool(route[1]), str(pin or "")))[0])
_HELPER_CALL_KEYS: contextvars.ContextVar[dict | None] = contextvars.ContextVar("helper_call_keys", default=None)
@contextlib.contextmanager
def helper_call_scope(context: Any, values: Mapping[str, Any]):
    role = str(values.get("model_role") or "")
    if context is None or not role or is_acting_round_call(role): yield; return
    tctx, cid = getattr(context, "tool_context", None), uuid.uuid4().hex
    with _reconcile_lock(context):
        counts = context._active_helper_calls if isinstance(getattr(context, "_active_helper_calls", None), dict) else setattr(context, "_active_helper_calls", {}) or context._active_helper_calls
        aids = context._active_helper_ids if isinstance(getattr(context, "_active_helper_ids", None), dict) else setattr(context, "_active_helper_ids", {}) or context._active_helper_ids
        if not counts.get(role): aids.pop(role, None)
        peers = frozenset(aids.get(role, ()))
        aids.setdefault(role, set()).add(cid)
        counts[role], init_gen = counts.get(role, 0) + 1, getattr(tctx, "_carried_gen", 0)
    tok = _HELPER_CALL_KEYS.set({"id": cid, "gen": init_gen, "peers": peers})
    try: yield
    finally:
        _HELPER_CALL_KEYS.reset(tok)
        with _reconcile_lock(context):
            if isinstance(cur_ids := getattr(context, "_active_helper_ids", None), dict) and role in cur_ids:
                cur_ids[role].discard(cid)
                if not cur_ids[role]: cur_ids.pop(role, None)
            counts[role] = max(0, counts.get(role, 1) - 1)
            if counts[role] == 0:
                counts.pop(role, None)
                for r_route, r_pin, max_gen, oid, ex_own in (getattr(context, "_deferred_helper_clears", None) or {}).pop(role, ()): clear_carried_excluded_pin(getattr(context, "tool_context", None), role, helper=True, route=r_route, pin=r_pin, max_gen=max_gen, owner_id=oid, exclude_owners=ex_own)
def is_acting_forced_call() -> bool: return _ACTING_FORCED_CALL.get()[0]
def forced_clear_deferred() -> bool: return _ACTING_FORCED_CALL.get()[1]
def active_forced_context() -> Any: return _ACTING_FORCED_CALL.get()[2]
def _forced_acting_role(forced_ctx: Any) -> str:
    from ouroboros.model_slots import acting_model_role, task_model_role
    tctx = getattr(getattr(forced_ctx, "tools", None), "_ctx", None) if forced_ctx is not None else None
    if tctx is None and forced_ctx is None:
        from ouroboros.model_wait import current_model_wait
        tctx = getattr(current_model_wait(), "tool_context", None)
    return "" if (forced_ctx is None and tctx is None) else task_model_role({"model_role": acting_model_role(tctx, model_role=getattr(forced_ctx, "model_role", "")), "task_metadata": getattr(tctx, "task_metadata", {}) or {}}, context_fit_plan=getattr(tctx, "context_fit_plan", None))
def is_acting_round_call(role: str, *, round_wake: bool | None = None) -> bool:
    if round_wake is not None: return bool(round_wake)
    if is_acting_forced_call() and (not (fr := _forced_acting_role(active_forced_context())) or not role or role == fr): return True
    from ouroboros.model_wait import _REPREPARE
    return bool(((_REPREPARE.get() or {}).get(role) or (0, 0, 0))[2])
def _carried_key(role: str, *, helper: bool = False) -> str:
    if not helper: return role
    from ouroboros.route_choice import _HELPER_SLOT_ROLES
    return f"helper:{role}" if (role in _HELPER_SLOT_ROLES or role == "heavy") else role
def _helper_dest_key(role: str, route: tuple, pin: str = "") -> str:
    base = _carried_key(role, helper=True)
    if not base.startswith("helper:"): return base
    from ouroboros.failure_classification import retry_route
    return f"{base}|{int(bool(route[1]))}|{retry_route(str(route[0] or ''), bool(route[1]))}|{pin}"
def _override_matches(context: Any, role: str, route: tuple, account: Any) -> bool:
    if not (ovr := (getattr(context, "overrides", None) or {}).get(role)): return False
    if getattr(account, "unsettled_provisional", False) or getattr(account, "settings_binding", None) is not None or bool(getattr(account, "ignored_slot", ())): return False
    if not _same_route_dest(route, (str(ovr.get("model") or ""), bool(ovr.get("use_local")))): return False
    return "model_account_override" not in ovr or (account is None and ovr["model_account_override"] is None) or (account is not None and str(account) == str(ovr["model_account_override"]))
def _pick_busy_item(raw_items: Any, route: tuple, account: Any = None, *, allow_mismatch: bool = False) -> tuple[dict | None, bool]:
    items = [raw_items] if isinstance(raw_items, Mapping) else [it for it in (raw_items or ()) if isinstance(it, Mapping)]
    same = [it for it in items if _same_route_dest((str((it.get("route") or ("", False))[0] or ""), bool((it.get("route") or ("", False))[1])), route)]
    if not same: return None, False
    intents = {str(it.get("account_intent") or "") for it in same}
    if len(same) != len(items) or len(intents) > 1: return None, True
    if account is not None and not allow_mismatch and str(account) not in intents: return None, True
    return same[0], False
def _carried_table(ctx: Any, *, reconcile: bool = True, waiter: Any = None) -> dict:
    if ctx is None: return {}
    with _reconcile_lock(waiter if waiter is not None else ctx):
        waiter = waiter or _reconcile_waiter(ctx)
        if isinstance(pending := (getattr(waiter, "_pending_carried_excluded_pins", None) if waiter is not None else None), Mapping) and pending:
            waiter._pending_carried_excluded_pins = None; restore_carried_excluded_pins(ctx, pending, reconcile=reconcile, waiter=waiter)
        if reconcile: _reconcile_staged_unsettled(ctx, waiter=waiter); _scrub_carried_invalidations(ctx)
        return table if isinstance(table := getattr(ctx, "_carried_excluded_pins", None), dict) else {}
def _filter_self_exclusion(role: str, route: tuple, pin: Any, ignored_slot: tuple) -> tuple:
    if not role or not ignored_slot: return ignored_slot
    cur, conn = (str(route[0] or ""), bool(route[1]), str(pin or "")), None
    if any(len(s) >= 5 and s[4] is not None and s[0] == role and same_route_binding(cur, s[1:4]) for s in exclusion_slots(ignored_slot)):
        from ouroboros.route_choice import api_connection_watch_state
        conn = api_connection_watch_state(cur[0], cur[1])
    return merge_exclusions(*(s for s in exclusion_slots(ignored_slot) if not (s[0] == role and same_route_binding(cur, s[1:4]) and (len(s) < 5 or s[4] is None or s[4] == conn or (conn is not None and s[4] == ("", conn[1]))))))
def _merge_carried_ignored(table: dict, key: str, role: str, extra_ignored: tuple) -> None:
    if not extra_ignored or not (entry := table.get(key)): return
    route, prev = entry
    if not (merged := _filter_self_exclusion(role, route, prev, merge_exclusions(getattr(prev, "ignored_slot", ()), extra_ignored))): return
    table[key] = (route, _rewrap_pin(prev, merged, binding=getattr(prev, "settings_binding", None) or (str(route[0] or ""), bool(route[1]), str(prev or "")), acting=getattr(prev, "acting_pin", not str(key).startswith("helper:"))))
def _attach_acting_exclusion(ctx: Any, table: dict, key: str, role: str, acting_route: tuple, extra_ignored: tuple) -> None:
    if not extra_ignored: return
    ex_map = getattr(ctx, "_carried_role_exclusions", None)
    if (entry := table.get(key)) and _same_route_dest(entry[0], acting_route):
        if not pin_is_excluded(role, entry[0], entry[1], extra_ignored): _merge_carried_ignored(table, key, role, extra_ignored); return
        extra_ignored = merge_exclusions(getattr(table.pop(key)[1], "ignored_slot", ()), extra_ignored)
    else:
        if entry is not None: extra_ignored = merge_exclusions(getattr(table.pop(key)[1], "ignored_slot", ()), extra_ignored)
        all_ex = merge_exclusions(extra_ignored, ex_map.get(role, ()) if isinstance(ex_map, Mapping) else ())
        hd_pin = hd_a[2] if (isinstance(hd_a := (getattr(ctx, "_handover_dest", None) or {}).get(role), tuple) and len(hd_a) == 3 and hd_a[2] is not None and _same_route_dest(hd_a[1], acting_route)) else None
        fp = adopted_fallback_pin(ctx, role, acting_route, allow_trial=True) if role.startswith("fallback:") else _fitted_plan_pin(ctx, role, acting_route)
        a_pin = (fp if (fp is not None and not pin_is_excluded(role, acting_route, fp, all_ex)) else (hd_pin if (not role.startswith("fallback:") and hd_pin is not None and not pin_is_excluded(role, acting_route, hd_pin, all_ex) and not _pin_retry_after_held(ctx, acting_route, hd_pin)) else None))
        if a_pin is not None:
            if isinstance(ex_map, dict): ex_map.pop(role, None)
            if (filtered := _filter_self_exclusion(role, acting_route, a_pin, all_ex)): table[key] = (acting_route, settings_pin(a_pin, (*acting_route, a_pin), verified_retry=True, restore_none=True, ignored_slot=filtered, acting_pin=True))
            return
    if not isinstance(ex_map, dict): ex_map = ctx._carried_role_exclusions = {}
    ex_map[role] = merge_exclusions(ex_map.get(role, ()), extra_ignored)
def _stamp_helper_slots(ctx: Any, target_k: str, hp: str, slots: tuple, eff_owner: str, migrated: dict | None = None, *, restored: bool = False, fixed_gen: int | None = None) -> None:
    smeta = ctx._helper_slot_meta if isinstance(getattr(ctx, "_helper_slot_meta", None), dict) else setattr(ctx, "_helper_slot_meta", {}) or ctx._helper_slot_meta
    kgen = ctx._carried_key_gen if isinstance(getattr(ctx, "_carried_key_gen", None), dict) else setattr(ctx, "_carried_key_gen", {}) or ctx._carried_key_gen
    new_gen = 0
    for s in exclusion_slots(slots):
        ek, wk, og = _exclusion_key(s), getattr(s, "wait_key", None), int(getattr(s, "origin_gen", 0) or 0)
        cur = smeta.get((target_k, ek))
        if not isinstance(cur, dict):
            cur = dict(migrated[ek]) if (migrated and isinstance(migrated.get(ek), dict)) else {}
            smeta[(target_k, ek)] = cur
        if wk is not None:
            if any(owk == wk for _, owk in cur): continue
            if found := next(((o_key, og_v) for (ok, oek), ov in smeta.items() if oek == ek and ok != target_k and isinstance(ov, dict) and (ok == hp or str(ok).startswith(f"{hp}|")) for o_key, og_v in ov.items() if o_key[1] == wk), None):
                cur[found[0]] = found[1]; continue
        elif og > 0:
            if cur: continue
            if found_d := next((dict(ov) for (ok, oek), ov in smeta.items() if oek == ek and ok != target_k and isinstance(ov, dict) and ov and (ok == hp or str(ok).startswith(f"{hp}|"))), None):
                cur.update(found_d); continue
        elif (eff_owner, None) in cur: continue
        if restored or fixed_gen is not None: g_v = 0 if restored else int(fixed_gen); cur[(eff_owner, wk)] = g_v; kgen[target_k] = max(kgen.get(target_k, 0), g_v); continue
        if not new_gen: new_gen = getattr(ctx, "_carried_gen", 0) + 1; ctx._carried_gen = new_gen
        cur[(eff_owner, wk)] = new_gen
    if new_gen: kgen[target_k] = max(kgen.get(target_k, 0), new_gen)
def carry_excluded_pin(ctx: Any, role: str, route: tuple, pin: Any, *, acting: bool = True, owner_id: str = "", restored: bool = False, fixed_gen: int | None = None, rebind: bool = False) -> Any:
    """Carry a role's active exclusion pin across same-round redials, recovery, and forced sends."""
    if ctx is None or not role: return pin
    with _reconcile_lock(ctx):
        _scrub_carried_invalidations(ctx)
        if not (raw_ig := getattr(pin, "ignored_slot", ())): return pin
        if not (extra := _filter_invalidated_exclusions(ctx, _filter_self_exclusion(role, route, pin, raw_ig))): _scrub_carried_invalidations(ctx); return pin
        table = _carried_table(ctx, reconcile=False)
        if getattr(ctx, "_carried_excluded_pins", None) is not table or not isinstance(getattr(ctx, "_carried_excluded_pins", None), dict):
            table = dict(table); ctx._carried_excluded_pins = table
        hp, key = _carried_key(role, helper=True), (role if acting else _helper_dest_key(role, route, str(pin or "")))
        eff_owner = owner_id or (st["id"] if not acting and isinstance(st := _HELPER_CALL_KEYS.get(), Mapping) else "")
        acting_route = orig_acting = (str(getattr(ctx, "active_model", "") or ""), bool(getattr(ctx, "active_use_local", False)))
        existing, ex_map = table.get(key), getattr(ctx, "_carried_role_exclusions", None)
        if acting and not rebind and isinstance(hd_map := getattr(ctx, "_handover_dest", None), dict) and isinstance(hd := hd_map.get(role), tuple) and len(hd) >= 2:
            if _same_route_dest(hd[0], acting_route) and (len(hd) == 3 or (existing is not None and _same_route_dest(existing[0], hd[1])) or (existing is None and isinstance(ex_map, Mapping) and role in ex_map)): acting_route = hd[1]
            elif not _same_route_dest(hd[0], acting_route) and not _same_route_dest(hd[1], acting_route): hd_map.pop(role, None)
        existing_ig = carried_ignored_slot(ctx, role, acting=acting, reconcile=False)
        if acting and any(not int(getattr(s, "origin_gen", 0) or 0) for s in exclusion_slots(extra)):
            gen_e = getattr(ctx, "_carried_gen", 0) + 1; ctx._carried_gen = gen_e; extra = _stamp_slot_gen(extra, gen_e)
        if not acting:
            orphaned, mig, smeta = (), {}, (getattr(ctx, "_helper_slot_meta", None) or {})
            for k in [k for k, e in table.items() if (k == hp or str(k).startswith(f"{hp}|")) and pin_is_excluded(role, e[0], e[1], extra)]:
                pop_ig = getattr(table.pop(k)[1], "ignored_slot", ())
                for s in exclusion_slots(pop_ig):
                    if isinstance(old_m := smeta.pop((k, ek := _exclusion_key(s)), None), dict): mig.setdefault(ek, {}).update(old_m)
                orphaned = merge_exclusions(orphaned, pop_ig)
            if orphaned:
                if not isinstance(ex_map, dict): ex_map = ctx._carried_role_exclusions = {}
                _stamp_helper_slots(ctx, hp, hp, comb := merge_exclusions(orphaned, extra), eff_owner, mig, restored=restored, fixed_gen=fixed_gen)
                ex_map[hp] = _stamp_slot_gen(merge_exclusions(ex_map.get(hp, ()), comb), fixed_gen if fixed_gen is not None else getattr(ctx, "_carried_gen", 0))
            existing = table.get(key)
        if existing_ig and pin_is_excluded(role, route, pin, existing_ig):
            if acting:
                if existing and _same_route_dest(existing[0], route) and not pin_is_excluded(role, existing[0], existing[1], extra): _merge_carried_ignored(table, key, role, extra)
                else:
                    orphaned = getattr(table.pop(key)[1], "ignored_slot", ()) if (existing and pin_is_excluded(role, existing[0], existing[1], extra)) else ()
                    if not isinstance(ex_map, dict): ex_map = ctx._carried_role_exclusions = {}
                    ex_map[role] = merge_exclusions(ex_map.get(role, ()), orphaned, extra)
            else:
                if (hk := next((k for k, e in table.items() if (k == hp or str(k).startswith(f"{hp}|")) and not pin_is_excluded(role, e[0], e[1], extra)), None)):
                    _stamp_helper_slots(ctx, hk, hp, extra, eff_owner, restored=restored, fixed_gen=fixed_gen); _merge_carried_ignored(table, hk, role, _stamp_slot_gen(extra, fixed_gen if fixed_gen is not None else getattr(ctx, "_carried_gen", 0)))
                else:
                    if not isinstance(ex_map, dict): ex_map = ctx._carried_role_exclusions = {}
                    _stamp_helper_slots(ctx, hp, hp, extra, eff_owner, restored=restored, fixed_gen=fixed_gen); ex_map[hp] = _stamp_slot_gen(merge_exclusions(ex_map.get(hp, ()), extra), fixed_gen if fixed_gen is not None else getattr(ctx, "_carried_gen", 0))
            return pin
        foreign_trial = (not rebind and acting and acting_route[0] and not _same_route_dest(acting_route, route)
                         and ((existing is not None and _same_route_dest(existing[0], acting_route)) or _is_acting_adopted_fallback(ctx, role, *acting_route)
                              or (not role.startswith("fallback:") and (not (lr := getattr(ctx, "_lead_role", None)) or lr == role) and (not (pr := getattr(getattr(ctx, "context_fit_plan", None), "model_role", None)) or pr == role))))
        if foreign_trial:
            _attach_acting_exclusion(ctx, table, key, role, acting_route, extra); key, existing = f"trial:{role}", table.get(f"trial:{role}")
        merged_ignored = merge_exclusions(extra, getattr(existing[1], "ignored_slot", ())) if (existing and _same_route_dest(existing[0], route)) else extra
        if acting and not foreign_trial:
            if existing is not None and not _same_route_dest(existing[0], route) and (displaced := getattr(existing[1], "ignored_slot", ())):
                if not isinstance(ex_map, dict): ex_map = ctx._carried_role_exclusions = {}
                ex_map[role] = merge_exclusions(ex_map.get(role, ()), displaced)
            if isinstance(ex_map, dict) and role in ex_map:
                same_ex = tuple(s for s in exclusion_slots(ex_map[role]) if _same_route_dest(s[1:3], route))
                other_ex = tuple(s for s in exclusion_slots(ex_map[role]) if not _same_route_dest(s[1:3], route))
                if same_ex: merged_ignored = merge_exclusions(merged_ignored, *same_ex)
                wit_wk = {(_base_excl_key(s), getattr(s, "wait_key", None)) for s in exclusion_slots(merged_ignored) if len(s) == 5 and s[4] is not None and getattr(s, "wait_key", None) is not None}
                wit_any = {_base_excl_key(s) for s in exclusion_slots(merged_ignored) if len(s) == 5 and s[4] is not None}
                if wit_any: other_ex = tuple(s for s in other_ex if not ((len(s) < 5 or s[4] is None) and (((swk := getattr(s, "wait_key", None)) is not None and (_base_excl_key(s), swk) in wit_wk) or (swk is None and _base_excl_key(s) in wit_any))))
                if other_ex: ex_map[role] = merge_exclusions(*other_ex)
                else: ex_map.pop(role, None)
        if not (merged_ignored := _filter_invalidated_exclusions(ctx, _filter_self_exclusion(role, route, pin, merged_ignored))): return pin
        if not acting:
            _stamp_helper_slots(ctx, key, hp, extra, eff_owner, restored=restored, fixed_gen=fixed_gen)
            merged_ignored = _stamp_slot_gen(merged_ignored, fixed_gen if fixed_gen is not None else getattr(ctx, "_carried_gen", 0))
        else:
            gen = getattr(ctx, "_carried_gen", 0) + 1; ctx._carried_gen = gen; merged_ignored = _stamp_slot_gen(merged_ignored, gen)
            (ctx._carried_key_gen if isinstance(getattr(ctx, "_carried_key_gen", None), dict) else setattr(ctx, "_carried_key_gen", {}) or ctx._carried_key_gen)[key] = gen
        stored_pin = _rewrap_pin(pin, merged_ignored, binding=getattr(pin, "settings_binding", None) or (str(route[0] or ""), bool(route[1]), str(pin or "")), verified=True, acting=acting)
        table[key] = ((str(route[0] or ""), bool(route[1])), stored_pin)
        if acting and rebind and orig_acting[0] and not _same_route_dest(orig_acting, route): (ctx._handover_dest if isinstance(getattr(ctx, "_handover_dest", None), dict) else setattr(ctx, "_handover_dest", {}) or ctx._handover_dest)[role] = (orig_acting, (str(route[0] or ""), bool(route[1])))
        if acting and not foreign_trial and not pin_is_excluded(role, route, pin, merged_ignored): remember_adopted_fallback_pin(ctx, role, route, str(pin or ""))
        return stored_pin
def end_fallback_trial(ctx: Any, snapshot: dict | None = None, *, adopted: bool = False) -> None:
    if ctx is None: return
    with _reconcile_lock(ctx):
        ctx._in_fallback_trial = False; ctx._primary_trial_follows = None; _scrub_carried_invalidations(ctx)
        table, ex_map = getattr(ctx, "_carried_excluded_pins", None), getattr(ctx, "_carried_role_exclusions", None)
        acting, trial_ignored = (str(getattr(ctx, "active_model", "") or ""), bool(getattr(ctx, "active_use_local", False))), {}
        if isinstance(table, dict):
            for k in [key for key in table if str(key).startswith("trial:")]:
                entry, base = table.pop(k), k[6:]
                if adopted:
                    displaced = getattr(table.get(base)[1], "ignored_slot", ()) if base in table else ()
                    trial_ex, role_ex = getattr(entry[1], "ignored_slot", ()), (ex_map.get(base, ()) if isinstance(ex_map, Mapping) else ())
                    all_ex = _filter_invalidated_exclusions(ctx, merge_exclusions(displaced, trial_ex, role_ex))
                    if _same_route_dest(entry[0], acting) and not pin_is_excluded(base, entry[0], entry[1], all_ex):
                        same_ex = tuple(s for s in exclusion_slots(all_ex) if _same_route_dest(s[1:3], entry[0]))
                        other_ex = tuple(s for s in exclusion_slots(all_ex) if not _same_route_dest(s[1:3], entry[0]))
                        if (pin_ig := _filter_self_exclusion(base, entry[0], entry[1], merge_exclusions(_filter_invalidated_exclusions(ctx, trial_ex), *same_ex))):
                            table[base] = (entry[0], _rewrap_pin(entry[1], pin_ig, binding=getattr(entry[1], "settings_binding", None) or (*entry[0], str(entry[1])), verified=bool(getattr(entry[1], "verified_retry", True)), acting=True))
                        else: table.pop(base, None)
                        if other_ex: (ex_map if isinstance(ex_map, dict) else setattr(ctx, "_carried_role_exclusions", {}) or ctx._carried_role_exclusions)[base] = merge_exclusions(*other_ex); ex_map = ctx._carried_role_exclusions
                        elif isinstance(ex_map, dict): ex_map.pop(base, None)
                    else:
                        table.pop(base, None)
                        if all_ex: (ex_map if isinstance(ex_map, dict) else setattr(ctx, "_carried_role_exclusions", {}) or ctx._carried_role_exclusions)[base] = all_ex; ex_map = ctx._carried_role_exclusions
                else: trial_ignored[base] = merge_exclusions(trial_ignored.get(base, ()), getattr(entry[1], "ignored_slot", ()))
        if adopted and isinstance(ap := getattr(ctx, "_adopted_fallback_pin", None), tuple) and len(ap) == 3 and (not _same_route_dest(ap[1], acting) or pin_is_excluded(ap[0], ap[1], ap[2], carried_ignored_slot(ctx, ap[0], reconcile=False))): ctx._adopted_fallback_pin = None
        if not adopted:
            restored = dict(table) if isinstance(table, dict) else {}
            for k in [key for key in restored if not str(key).startswith(("helper:", "trial:")) and _is_acting_adopted_fallback(ctx, key, *acting) and not _same_route_dest(restored[key][0], acting)]:
                trial_ignored[k] = merge_exclusions(trial_ignored.get(k, ()), getattr(restored.pop(k)[1], "ignored_slot", ()))
            for k, entry in (snapshot or {}).items():
                if not str(k).startswith(("helper:", "trial:")) and _same_route_dest(entry[0], acting):
                    cur, old_ig = restored.get(k), getattr(entry[1], "ignored_slot", ())
                    if not (clean_ig := _filter_invalidated_exclusions(ctx, old_ig)): continue
                    if clean_ig != old_ig: entry = (entry[0], _rewrap_pin(entry[1], clean_ig, acting=getattr(entry[1], "acting_pin", True)))
                    if (cur is None or not _same_route_dest(cur[0], acting)) and not pin_is_excluded(k, entry[0], entry[1], (getattr(ctx, "_carried_role_exclusions", None) or {}).get(k, ())):
                        restored[k] = entry
                        if cur is not None: trial_ignored[k] = merge_exclusions(trial_ignored.get(k, ()), getattr(cur[1], "ignored_slot", ()))
            for role, extra in trial_ignored.items():
                if clean_ex := _filter_invalidated_exclusions(ctx, extra): _attach_acting_exclusion(ctx, restored, role, role, acting, clean_ex)
            if restored or isinstance(table, dict): ctx._carried_excluded_pins = restored
def carry_held_exclusion(ctx: Any, role: str, binding: tuple, account: Any, carry_pin: Any = None) -> None:
    src = account if getattr(account, "ignored_slot", ()) else carry_pin
    if ctx is None or not getattr(src, "ignored_slot", ()): return
    carry_excluded_pin(ctx, role, binding[:2], account if account is src else settings_pin(binding[2], binding, restore_none=bool(getattr(src, "restore_none", False)), ignored_slot=getattr(src, "ignored_slot", ())))
def carried_excluded_pin(ctx: Any, role: str, route: tuple, *, acting: bool = True, pin: Any = None, reconcile: bool = True) -> Optional[str]:
    if ctx is None: return None
    with _reconcile_lock(ctx):
        table, role_ig = _carried_table(ctx, reconcile=reconcile), carried_ignored_slot(ctx, role, acting=acting, reconcile=False)
        if acting:
            for k in ((f"trial:{role}", role) if getattr(ctx, "_in_fallback_trial", False) else (role,)):
                if (entry := table.get(k)) and _same_route_dest(entry[0], route) and not pin_is_excluded(role, route, entry[1], role_ig): return entry[1]
            return None
        hp = _carried_key(role, helper=True)
        matches = [e[1] for k, e in table.items() if (k == hp or str(k).startswith(f"{hp}|")) and _same_route_dest(e[0], route) and not pin_is_excluded(role, route, e[1], role_ig)]
        if not matches: return None
        chosen = next((p for p in matches if str(p) == str(pin)), None) if pin is not None else (matches[0] if len({str(p) for p in matches}) == 1 else None)
        if chosen is None: return None
        merged = _filter_self_exclusion(role, route, chosen, merge_exclusions(getattr(chosen, "ignored_slot", ()), role_ig))
        return _rewrap_pin(chosen, merged, binding=getattr(chosen, "settings_binding", None) or (*route, str(chosen)), acting=False) if (merged and _slots_differ(merged, getattr(chosen, "ignored_slot", ()))) else chosen
def carried_ignored_slot(ctx: Any, role: str = "", *, acting: bool = True, reconcile: bool = True) -> tuple:
    if ctx is None: return ()
    with _reconcile_lock(ctx):
        table, ex_map = _carried_table(ctx, reconcile=reconcile), getattr(ctx, "_carried_role_exclusions", None)
        if not acting:
            if not role: return ()
            hp = _carried_key(role, helper=True)
            h_raw = tuple(getattr(p, "ignored_slot", ()) for k, (_, p) in table.items() if k == hp or str(k).startswith(f"{hp}|")) + ((ex_map.get(hp, ()),) if isinstance(ex_map, Mapping) else ())
            return merge_exclusions(*(item for s in h_raw for item in exclusion_slots(s) if item[0] == role)) if h_raw else ()
        entries = [val for key, val in table.items() if not str(key).startswith("helper:") and (getattr(ctx, "_in_fallback_trial", False) or not str(key).startswith("trial:"))]
        extra = (tuple(v for k, v in ex_map.items() if not str(k).startswith("helper:")) if not role else (ex_map.get(role, ()),)) if isinstance(ex_map, Mapping) else ()
        if not (raw := tuple(getattr(pin, "ignored_slot", ()) for _, pin in entries) + extra): return ()
        return merge_exclusions(*raw) if not role else merge_exclusions(*(item for slot_set in raw for item in exclusion_slots(slot_set) if item[0] == role))
def pin_is_excluded(role: str, route: tuple, pin: Any, ignored_slot: tuple = ()) -> bool:
    return pin is not None and bool(slots := merge_exclusions(getattr(pin, "ignored_slot", ()), ignored_slot)) and slot_is_excluded(role, (str(route[0] or ""), bool(route[1]), str(pin)), slots)
def unsettled_provisional_pin(ctx: Any, role: str, route: tuple, *, acting: bool = True, reconcile: bool = True) -> Optional[str]:
    if ctx is None or not role: return None
    with _reconcile_lock(ctx):
        key = _carried_key(role, helper=not acting)
        if not (raw_items := (_reconcile_staged_unsettled(ctx) if reconcile else (getattr(ctx, "_unsettled_busy_entries", None) or {})).get(key)): return None
        item, ambig = _pick_busy_item(raw_items, route); role_ig = carried_ignored_slot(ctx, role, acting=acting, reconcile=False)
        if item is not None:
            raw = item.get("route") or ("", False); item_route = (str(raw[0] or ""), bool(raw[1])); acct = str(item.get("account_intent") or "")
            return None if pin_is_excluded(role, item_route, acct, role_ig) else settings_pin(acct, (*item_route, acct), restore_none=bool(item.get("restore_none", False)), unsettled_provisional=True, acting_pin=acting)
        if not ambig and acting and (a_pin := adopted_fallback_pin(ctx, role, route)) is not None and not pin_is_excluded(role, route, a_pin, role_ig):
            return settings_pin(a_pin, (*route, a_pin), restore_none=True, unsettled_provisional=True, acting_pin=True)
        return None
def _carried_pin_value(role: str, route: tuple, pin: Any, *, adopted: bool = False, keep_verified: bool = False) -> Optional[str]:
    if pin is None or pin_is_excluded(role, route, pin): return None
    if exclusion_stands(pin, role): return pin
    from ouroboros.llm_route_options import slot_foreign_account
    if getattr(pin, "ignored_slot", ()) and slot_foreign_account(er := _exclusion_role(pin.ignored_slot, role), str(route[0] or ""), bool(route[1]), any_dest=adopted):
        if keep_verified and getattr(pin, "verified_retry", False) and not slot_foreign_account(er, str(route[0] or ""), bool(route[1])): return pin
        return settings_pin(str(pin), getattr(pin, "settings_binding", None), verified_retry=False, restore_none=bool(getattr(pin, "restore_none", False)), ignored_slot=pin.ignored_slot, follow_settings=getattr(pin, "follow_settings", True), acting_pin=getattr(pin, "acting_pin", None))
    return None
def standing_carried_pin(ctx: Any, role: str, route: tuple, *, reconcile: bool = True) -> Optional[str]:
    if ctx is None: return None
    with _reconcile_lock(ctx):
        carried, ad_s = carried_excluded_pin(ctx, role, route, reconcile=reconcile), is_adopted_fallback(ctx, role, str(route[0] or ""), bool(route[1]))
        if role in (getattr(ctx, "_unsettled_busy_entries", None) or {}): return unsettled_provisional_pin(ctx, role, route, reconcile=False)
        if (pin := _carried_pin_value(role, route, carried, adopted=ad_s, keep_verified=ad_s and _fitted_plan_pin(ctx, role, route) != str(carried or ""))) is not None: return pin
        if (prov := unsettled_provisional_pin(ctx, role, route, reconcile=False)) is not None: return prov
        if carried is None and (a_pin := adopted_fallback_pin(ctx, role, route)) is not None and not pin_is_excluded(role, route, a_pin, role_ig := carried_ignored_slot(ctx, role, reconcile=False)):
            from ouroboros.llm_route_options import slot_foreign_account; from ouroboros.route_choice import live_route_scope
            with live_route_scope():
                if slot_foreign_account(role, str(route[0] or ""), bool(route[1]), any_dest=True) or (role_ig and _ignored_switch_stands(role, role_ig)): return settings_pin(a_pin, (*route, a_pin), restore_none=True, ignored_slot=role_ig, acting_pin=True)
        return None
def carried_fallback_route(ctx: Any, role: str, *, reconcile: bool = True) -> tuple[str, bool, Any] | None:
    if ctx is None: return None
    with _reconcile_lock(ctx):
        table, role_ig = _carried_table(ctx, reconcile=reconcile), carried_ignored_slot(ctx, role, reconcile=False)
        if (raw_items := (getattr(ctx, "_unsettled_busy_entries", None) or {}).get(role)):
            items = [raw_items] if isinstance(raw_items, Mapping) else [it for it in raw_items if isinstance(it, Mapping)]
            if len(items) == 1:
                raw = items[0].get("route") or ("", False); route = (str(raw[0] or ""), bool(raw[1])); acct = str(items[0].get("account_intent") or "")
                if not pin_is_excluded(role, route, acct, role_ig): return (route[0], route[1], settings_pin(acct, (*route, acct), restore_none=bool(items[0].get("restore_none", False)), unsettled_provisional=True, acting_pin=True))
            return None
        if (entry := table.get(role)) and not pin_is_excluded(role, entry[0], entry[1], role_ig) and exclusion_stands(entry[1], role): return (entry[0][0], entry[0][1], entry[1])
        return None
def clear_carried_excluded_pin(ctx: Any, role: str = "", *, helper: bool = False, route: tuple | None = None, pin: Any = None, max_gen: int | None = None, owner_id: str = "", exclude_owners: Any = (), reconcile: bool = True) -> None:
    if ctx is None: return
    with _reconcile_lock(ctx):
        table, ex_map, key_gen, smeta = _carried_table(ctx, reconcile=reconcile), getattr(ctx, "_carried_role_exclusions", None), (getattr(ctx, "_carried_key_gen", None) or {}), (getattr(ctx, "_helper_slot_meta", None) or {})
        def _keep_helper_slots(bk: str, slots: tuple, *, match_route: tuple | None = None) -> tuple:
            kept, touched = [], {}
            for s in exclusion_slots(slots):
                if match_route is not None and not _same_route_dest(s[1:3], match_route): kept.append(s); continue
                ek, swk = _exclusion_key(s), getattr(s, "wait_key", None)
                if ek not in touched:
                    owners = smeta.get((bk, ek))
                    if not isinstance(owners, dict): owners = {("", None): key_gen.get(bk, 0)}
                    if max_gen is None and not owner_id: rem = {}
                    elif owner_id: rem = {ok: g for ok, g in owners.items() if not (ok[0] == owner_id and (max_gen is None or g <= max_gen))}
                    else: rem = {ok: g for ok, g in owners.items() if not (g <= max_gen and (not ok[0] or ok[0] not in exclude_owners))}
                    if rem: smeta[(bk, ek)] = rem
                    else: smeta.pop((bk, ek), None)
                    touched[ek] = rem
                if (rem := touched[ek]) and (swk is None or any(owk == swk for _, owk in rem)): kept.append(s)
            return merge_exclusions(*kept)
        if table:
            if role and helper:
                hp = _carried_key(role, helper=True)
                for key in [k for k in table if k == hp or str(k).startswith(f"{hp}|")]:
                    if route is not None and (entry := table.get(key)) is not None and (not _same_route_dest(entry[0], route) or (pin is not None and str(entry[1]) != str(pin) and not pin_is_excluded(role, route, pin, getattr(entry[1], "ignored_slot", ())))): continue
                    e_route, e_pin = table[key]
                    if keep := _keep_helper_slots(key, getattr(e_pin, "ignored_slot", ())):
                        if keep != getattr(e_pin, "ignored_slot", ()): table[key] = (e_route, _rewrap_pin(e_pin, keep, acting=False))
                    else: table.pop(key, None); key_gen.pop(key, None)
            elif role: table.pop(role, None); key_gen.pop(role, None)
            else:
                for key in [k for k in table if str(k).startswith("helper:") == helper]: table.pop(key, None); key_gen.pop(key, None)
                if helper:
                    for mk in [mk for mk in smeta if str(mk[0]).startswith("helper:")]: smeta.pop(mk, None)
        if isinstance(ex_map, dict):
            if helper and role:
                hp = _carried_key(role, helper=True)
                if hp in ex_map:
                    if keep := _keep_helper_slots(hp, ex_map[hp], match_route=route): ex_map[hp] = keep
                    else: ex_map.pop(hp, None); key_gen.pop(hp, None)
            elif not helper and role: ex_map.pop(role, None)
            else:
                for key in [k for k in ex_map if str(k).startswith("helper:") == helper]: ex_map.pop(key, None)
        if not helper and isinstance(hd_c := getattr(ctx, "_handover_dest", None), dict): (hd_c.pop(role, None) if role else hd_c.clear())
        if reconcile: mark_consumed_unsettled_waits(ctx, role, helper=helper, route=route, max_gen=max_gen, owner_id=owner_id, exclude_owners=exclude_owners)
        if not helper and not role:
            ctx._active_recovery_scope = None
            w = _reconcile_waiter(ctx)
            has_live_waits = bool(getattr(w, "_settling_wait_ids", None)) or any(bool(b) for b in (getattr(w, "_unsettled_wait_exits", None), getattr(ctx, "_unsettled_wait_exits", None)) if isinstance(b, Mapping)) or any(isinstance(r, Mapping) and r.get("state") == "waiting" for r in (getattr(w, "waits", None) or {}).values())
            if not has_live_waits: ctx._pruned_fallback_exclusions, ctx._pruned_wait_keys = {}, set()
def followed_billing_role(ctx: Any, followed: str) -> str:
    """Preserve the task's admitted primary billing role (e.g. a following supervisor's) when following a Settings move."""
    primary = getattr(ctx, "primary_route", None)
    role = str(primary.get("role") or "") if isinstance(primary, Mapping) else ""
    if role and not role.startswith("fallback:"): return role
    from ouroboros.supervisor_route import supervisor_binding
    return supervisor_binding({"task_metadata": getattr(ctx, "task_metadata", {}) or {}})[1] or followed
def clear_followed_exclusion(ctx: Any, followed: str, *, reconcile: bool = True) -> None:
    clear_carried_excluded_pin(ctx, followed, reconcile=reconcile)
    if (billing := followed_billing_role(ctx, followed)) and billing != followed: clear_carried_excluded_pin(ctx, billing, reconcile=reconcile)
def carry_followed_move_exclusion(ctx: Any, followed: str, target: tuple[str, bool], *, extra_ignored: tuple = (), reconcile: bool = True) -> bool:
    if ctx is None: return True
    with _reconcile_lock(ctx):
        billing = followed_billing_role(ctx, followed)
        saved_ignored = merge_exclusions(extra_ignored, carried_ignored_slot(ctx, followed, reconcile=reconcile), carried_ignored_slot(ctx, billing, reconcile=False))
        orig_act, busy_m = (str(getattr(ctx, "active_model", "") or ""), bool(getattr(ctx, "active_use_local", False))), (getattr(ctx, "_unsettled_busy_entries", None) or {})
        has_pend = bool(orig_act[0] and not _same_route_dest(orig_act, target) and (_has_unsettled_wait(ctx, followed) or (billing and _has_unsettled_wait(ctx, billing)) or followed in busy_m or billing in busy_m))
        if not saved_ignored and not has_pend: return True
        from ouroboros.model_slots import kept_route_binding, prepared_model_binding; from ouroboros.model_wait import current_model_wait
        waiter, lookup_role = _reconcile_waiter(ctx) or current_model_wait(), followed or billing or "main"
        overrides = waiter.overrides if waiter is not None else None
        _, bound_acct = prepared_model_binding({"model_role": billing or lookup_role, "task_metadata": getattr(ctx, "task_metadata", {}) or {}}, overrides=overrides, send_route=target)
        live = kept_route_binding(*target, lookup_role, overrides={**(overrides or {}), lookup_role: {"model_account_override": bound_acct}} if bound_acct is not None else overrides)
        if saved_ignored and live and (slot_is_excluded(lookup_role, live, saved_ignored) or (billing and slot_is_excluded(billing, live, saved_ignored))): return False
        if saved_ignored and live: clear_followed_exclusion(ctx, followed, reconcile=False); carry_excluded_pin(ctx, billing or lookup_role, target, settings_pin(live[2], live, verified_retry=True, restore_none=True, ignored_slot=saved_ignored, acting_pin=True), acting=True, rebind=True)
        elif has_pend: (ctx._handover_dest if isinstance(getattr(ctx, "_handover_dest", None), dict) else setattr(ctx, "_handover_dest", {}) or ctx._handover_dest)[billing or lookup_role] = (orig_act, (str(target[0] or ""), bool(target[1])), (live[2] if live else None))
        return True
def live_slot_unusable(ctx: Any, role: str, binding: tuple, *, acting: bool = True, reconcile: bool = True) -> bool:
    if ctx is None or not role: return False
    with _reconcile_lock(ctx):
        key = _carried_key(role, helper=not acting)
        if (reconcile and _reconcile_staged_unsettled(ctx).get(key)) or key in (getattr(ctx, "_unsettled_busy_entries", None) or {}): return True
        if (ig := carried_ignored_slot(ctx, role, acting=acting, reconcile=False)) and (slot_is_excluded(role, binding, ig) or _ignored_switch_stands(role, ig)): return True
        act = (str(binding[0] or ""), bool(binding[1])) if binding else (str(getattr(ctx, "active_model", "") or ""), bool(getattr(ctx, "active_use_local", False)))
        if acting and is_adopted_fallback(ctx, role, *act):
            from ouroboros.llm_route_options import slot_foreign_account; from ouroboros.provider_models import provider_for_model
            return provider_for_model(act[0], use_local=act[1]) == "claudexor" and slot_foreign_account(role, *act, any_dest=True)
        return False
def carried_wait_exclusions(waiter: Any, role: str, *, from_settings: bool = False) -> tuple[tuple, bool]:
    if waiter is None or (not from_settings and role in (getattr(waiter, "overrides", None) or {})): return (), False
    with _reconcile_lock(waiter):
        ctx, acting = getattr(waiter, "tool_context", None), is_acting_round_call(role)
        if _carried_key(role, helper=not acting) in _reconcile_staged_unsettled(ctx, waiter=waiter): return (), True
        return (carried_ignored_slot(ctx, role, acting=acting, reconcile=False) if ctx is not None else ()), False
def route_choice_excluded(ctx: Any, role: str, *, reconcile: bool = True) -> bool:
    return bool(role) and (_ignored_switch_stands(role, carried_ignored_slot(ctx, role, reconcile=reconcile)) or role in (getattr(ctx, "_unsettled_busy_entries", None) or {}))
def resolve_carried_wrapup_account(owner: Any, role: str, route: tuple, account: Optional[str], overrides: dict | None) -> Optional[str]:
    if owner is None or role in (overrides or {}): return account
    from ouroboros.model_slots import kept_route_binding; from ouroboros.route_choice import live_route_scope
    with _reconcile_lock(owner), live_route_scope():
        carried, adopted = carried_excluded_pin(owner, role, route), is_adopted_fallback(owner, role, str(route[0] or ""), bool(route[1]))
        preview = bool(getattr(owner, "_route_preview", False))
        def _refuse() -> str:
            if preview: return settings_pin("", None, unresolved_hold=True)
            from ouroboros.model_wait import ModelWaitInterrupted; from ouroboros.route_choice import ROUTE_MOVED_WAKE
            raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
        if role in (getattr(owner, "_unsettled_busy_entries", None) or {}):
            return prov if (prov := unsettled_provisional_pin(owner, role, route, reconcile=False)) is not None else _refuse()
        if (applied := _carried_pin_value(role, route, carried, adopted=adopted, keep_verified=adopted and _fitted_plan_pin(owner, role, route) != str(carried or ""))) is not None: return applied
        role_ignored, a_pin = merge_exclusions(getattr(carried, "ignored_slot", ()), carried_ignored_slot(owner, role, reconcile=False)), adopted_fallback_pin(owner, role, route)
        adopted = is_adopted_fallback(owner, role, str(route[0] or ""), bool(route[1]))
        if account is None and adopted:
            from ouroboros.llm_route_options import slot_foreign_account; from ouroboros.provider_models import provider_for_model
            if slot_foreign_account(role, str(route[0] or ""), bool(route[1]), any_dest=True):
                if carried is not None and not pin_is_excluded(role, route, carried, role_ignored): return carried
                if a_pin is not None and not pin_is_excluded(role, route, a_pin, role_ignored): return settings_pin(a_pin, (*route, a_pin), restore_none=True, ignored_slot=role_ignored, acting_pin=True)
                if provider_for_model(str(route[0] or ""), use_local=bool(route[1])) == "claudexor" or live_slot_unusable(owner, role, (), reconcile=False): return _refuse()
        if not role_ignored:
            if account is None:
                live = kept_route_binding(*route, role, overrides=overrides)
                if live_slot_unusable(owner, role, live, reconcile=False): return _refuse()
                if adopted:
                    if live:
                        remember_adopted_fallback_pin(owner, role, route, live[2])
                        if preview: return settings_pin(live[2], live, restore_none=True, acting_pin=True)
                    elif preview:
                        from ouroboros.provider_models import provider_for_model
                        if provider_for_model(str(route[0] or ""), use_local=bool(route[1])) == "claudexor": return _refuse()
            return account
        if account is not None and getattr(account, "ignored_slot", ()): return account
        live = kept_route_binding(*route, role, overrides={role: {"model_account_override": account}} if account is not None else overrides)
        live_excl = (bool(live) and slot_is_excluded(role, live, role_ignored)) or (account is None and live_slot_unusable(owner, role, live, reconcile=False))
        if live and not live_excl:
            if adopted and account is None: remember_adopted_fallback_pin(owner, role, route, live[2])
            return settings_pin(live[2], live, restore_none=True if carried is None else bool(getattr(carried, "restore_none", False)), ignored_slot=role_ignored, acting_pin=True)
        if carried is not None and not pin_is_excluded(role, route, carried, role_ignored): return carried
        if a_pin is not None and not pin_is_excluded(role, route, a_pin, role_ignored): return settings_pin(a_pin, (*route, a_pin), restore_none=True, ignored_slot=role_ignored, acting_pin=True)
        if preview and adopted and account is None and not live:
            from ouroboros.provider_models import provider_for_model
            if provider_for_model(str(route[0] or ""), use_local=bool(route[1])) == "claudexor": return _refuse()
        return _refuse() if live_excl else account
from ouroboros.llm_claudexor_inputs import (adopted_verified_pin_ok as adopted_verified_pin_ok, check_active_forced_retry_after as check_active_forced_retry_after, forced_acting_account as forced_acting_account, forced_acting_account_fn as forced_acting_account_fn, forced_plan_account_matches as forced_plan_account_matches, rebind_forced_on_wake as rebind_forced_on_wake, reconcile_ultrafast_processing as reconcile_ultrafast_processing, resolve_adopted_foreign_pin as resolve_adopted_foreign_pin)  # noqa: E402
def task_binding_or_fallback(task: dict, *, context_fit_plan: Any, overrides: dict | None, send_route: tuple[str, bool], fallback: Any) -> tuple[Any, bool]:
    from ouroboros.llm_attempt import ConnectionUnavailable; from ouroboros.model_slots import task_model_binding
    try: return task_model_binding(task, context_fit_plan=context_fit_plan, overrides=overrides, send_route=send_route)[1], True
    except ConnectionUnavailable: return fallback, False
def _switch_may_be_saved(row: Mapping, owed: Any) -> bool:
    if not isinstance(owed, Mapping) or owed.get("action") != "switch" or not (req_id := owed.get("request_id")) or row.get("applied_request_id") == req_id: return False
    return row.get("saved_request_id") == req_id or (bool(owed.get("persist_role")) and row.get("_settings_unwritten_request_id") != req_id)
def _switch_slot_from_row(role: str, row: Mapping, owed: Mapping, *, wait_id: str = "") -> tuple:
    from ouroboros.model_slots import saved_model_role_binding
    base = (role, *saved_model_role_binding(role, owed["model"], owed["use_local"], owed["credential_profile_id"]))
    raw = (*base, tuple(row.get("_saved_fallback_connection") or ()) or None) if (row.get("saved_request_id") == owed.get("request_id") or row.get("_saved_fallback_connection")) else base
    wid = str(row.get("wait_id") or wait_id or "")
    return _tag_slot(raw, wait_key=(wid, str(owed.get("request_id") or "")) if wid else None)
def _parse_slot(s: Any) -> tuple | None:
    if not isinstance(s, (list, tuple)) or len(s) < 4: return None
    return (str(s[0]), str(s[1]), bool(s[2]), str(s[3]), tuple(s[4]) if isinstance(s[4], (list, tuple)) else None) if len(s) == 5 else (str(s[0]), str(s[1]), bool(s[2]), str(s[3]))
def _serialize_slot_list(ignored_slot: tuple) -> list: return [([str(s[0]), str(s[1]), bool(s[2]), str(s[3]), list(s[4]) if s[4] is not None else None] if len(s) == 5 else [str(s[0]), str(s[1]), bool(s[2]), str(s[3])]) for s in exclusion_slots(ignored_slot)]
def _ser_prov(slots: tuple) -> list: return [[list(wk) if (wk := getattr(s, "wait_key", None)) is not None else None, int(getattr(s, "origin_gen", 0) or 0)] for s in exclusion_slots(slots)]
def _deserialize_slot_list(raw_slots: Any, raw_prov: Any = None) -> tuple:
    prov_list, parsed = (raw_prov if isinstance(raw_prov, list) else []), []
    for i, raw in enumerate(raw_slots or ()):
        if (slot := _parse_slot(raw)) is None: continue
        if i < len(prov_list) and isinstance(p := prov_list[i], (list, tuple)):
            wk = tuple(p[0]) if len(p) >= 1 and isinstance(p[0], (list, tuple)) and len(p[0]) >= 2 else None
            slot = _tag_slot(slot, wait_key=wk, origin_gen=int(p[1] or 0) if len(p) >= 2 else 0)
        parsed.append(slot)
    return merge_exclusions(*parsed)
def _row_unapplied_exclusion(role: str, canonical: Any, *, wait_id: str = "") -> tuple:
    if not isinstance(canonical, Mapping): return ()
    wid, req_id = str(canonical.get("wait_id") or wait_id or ""), str((canonical.get("pending_action") or {}).get("request_id") or canonical.get("saved_request_id") or "")
    wk = (wid, req_id) if wid else None
    slots: list[tuple] = [_deserialize_slot_list(saved_ex, canonical.get("_unapplied_exclusion_prov"))] if (saved_ex := canonical.get("_unapplied_exclusion")) else []
    if _switch_may_be_saved(canonical, owed := canonical.get("pending_action")): slots.append(_switch_slot_from_row(role, canonical, owed, wait_id=wid))
    if role == "main": from ouroboros.llm_route_options import _main_save_slot_from_row; slots.append(_main_save_slot_from_row(canonical))
    return merge_exclusions(*(_tag_slot(s, wait_key=wk) for s in exclusion_slots(merged))) if ((merged := merge_exclusions(*slots)) and wk) else merged
def stamp_resolved_exclusion(value: dict, prior: Mapping, role: str, resolution: str) -> dict:
    if resolution != "model_switched" and (late_ex := _row_unapplied_exclusion(role, prior)): value["_unapplied_exclusion"], value["_unapplied_exclusion_prov"] = _serialize_slot_list(late_ex), _ser_prov(late_ex)
    return copy.deepcopy(prior)
def _live_followed_configured(ctx: Any) -> bool:
    if isinstance(getattr(ctx, "_primary_trial_follows", None), tuple): return True
    from ouroboros import lead_fact, route_choice
    followed = route_choice.follows(getattr(ctx, "route_choice", None))
    return (not followed or followed != "main" or route_choice.route_settings_view() is not route_choice._ABSENT
            or lead_fact._configured_following_primary("main") is not None)
def reject_incompatible_pin(model: Any, pin: Any) -> None:
    if inc := getattr(pin, "incompatible_reason", ""):
        from ouroboros.llm_attempt import ConnectionUnavailable; raise ConnectionUnavailable(str(model or "")[:120], inc)
def reprepare_wait_call(context: Any, step: Any, src_err: BaseException, attempts: list) -> tuple[Any, Any]:
    from ouroboros.model_wait import ModelWaitInterrupted
    try:
        next_vals = step()
        return next_vals, context.reprepare(next_vals["model_role"], next_vals)
    except BaseException as rep_err:
        abandoned = getattr(src_err, "receiver_abandoned", False) or getattr(rep_err, "receiver_abandoned", False)
        if attempts and not getattr(rep_err, "receiver_abandoned", False): rep_err.ledger_attempt_ids = list(dict.fromkeys([*attempts, *(getattr(rep_err, "ledger_attempt_ids", None) or ())]))
        if not abandoned and getattr(rep_err, "physical_attempt_capture", None) is None and getattr(src_err, "physical_attempt_capture", None) is not None: rep_err.physical_attempt_capture = src_err.physical_attempt_capture
        if not abandoned and isinstance(rep_err, ModelWaitInterrupted) and rep_err.previous_error is None: rep_err.previous_error = src_err
        raise


def reprepare_helper_rebind(context: Any, values: dict, error: BaseException, attempts: list) -> tuple | None:
    """Rebind only followed helpers, retaining custody of attempts not abandoned by the receiver."""
    from ouroboros.model_slots import apply_wait_rebind

    target = getattr(error, "helper_rebind", None)
    follows = values.get("follow_settings_slot", True) and getattr(values.get("model_account_override"), "follow_settings", True)
    if target is None or context.closed or not follows:
        return None
    if not getattr(error, "receiver_abandoned", False):
        last = getattr(getattr(error, "physical_attempt_capture", None), "attempt_id", "")
        attempts[:] = dict.fromkeys(filter(None, [*attempts, *(getattr(error, "ledger_attempt_ids", None) or ()), last]))
    return reprepare_wait_call(context, lambda: apply_wait_rebind(values, target), error, attempts)


def publish_wait_entry(waiter: Any, row: dict, check_control: Any, before_retry: Any = None) -> None:
    import time; from ouroboros import config, llm_route_options
    wid, lock = row.get("wait_id"), (getattr(waiter, "lock", None) or contextlib.nullcontext())
    tracking = waiter.__dict__.setdefault("_tracking_publish_ids", set()) if hasattr(waiter, "__dict__") else None
    if tracking is not None and wid:
        with lock: tracking.add(wid)
    try:
        while llm_route_options.publish_unless_busy(waiter._publish, row)[1]:
            check_control(); time.sleep(config.CLAUDEXOR_MODEL_POLL_INTERVAL_SEC); check_control()
            if before_retry is not None: before_retry()
    except BaseException:
        if wid not in (getattr(waiter, "_canonical_published_ids", None) or ()):
            row["state"] = "resolved"; waiter.quota_leave(row["wait_id"], str(row.get("_slot_id") or ""))
        raise
    finally:
        if wid:
            with lock:
                if tracking is not None: tracking.discard(wid)
                if isinstance(pub := getattr(waiter, "_canonical_published_ids", None), set): pub.discard(wid)
def _read_unsettled_row(waiter: Any, item: Mapping) -> tuple[dict | None, bool]:
    from ouroboros.store import StoreBusy
    if not (wait_id := str(item.get("wait_id") or "")): return None, False
    try:
        if waiter is not None and callable(getattr(waiter, "read_rows", None)): return (waiter.read_rows() or {}).get(wait_id), False
        if (root := str(item.get("drive_root") or "")) and (task_id := str(item.get("task_id") or "")):
            from ouroboros.model_wait import read_waits; return (read_waits(pathlib.Path(root), task_id) or {}).get(wait_id), False
    except StoreBusy: return None, True
    return None, False
def drain_owed_custody() -> None:
    from ouroboros import custody_owed
    if custody_owed.pending():
        tok = _HELPER_CALL_KEYS.set(None)
        try: custody_owed.drain()
        finally: _HELPER_CALL_KEYS.reset(tok)
def _drop_busy_wait(obj: Any, wait_id: str) -> None:
    if obj is None or not isinstance(busy := getattr(obj, "_unsettled_busy_entries", None), dict): return
    for k in list(busy):
        rem = [it for it in (busy[k] if isinstance(busy[k], list) else [busy[k]]) if isinstance(it, Mapping) and str(it.get("wait_id") or "") != wait_id]
        if rem: busy[k] = rem
        else: busy.pop(k, None)
def stage_passive_exit(waiter: Any, wait_id: str, role: str, from_settings: bool, kwargs: dict, account_intent: str, resolution: str, *, round_wake: bool):
    if not from_settings or resolution == "model_switched": return lambda: None
    prev, cid, tctx = kwargs.get("model_account_override"), (st["id"] if not round_wake and isinstance(st := _HELPER_CALL_KEYS.get(), Mapping) else ""), getattr(waiter, "tool_context", None)
    with waiter.lock:
        gen = (int(getattr(tctx, "_carried_gen", 0) or 0) + 1) if tctx is not None else 0
        if tctx is not None: tctx._carried_gen = gen
        meta = {"wait_id": wait_id, "role": role, "route": [str(kwargs.get("model") or ""), bool(kwargs.get("use_local"))], "account_intent": str(account_intent or ""), "from_settings": True, "restore_none": bool(prev is None or getattr(prev, "restore_none", False)), "resolution": resolution, "updated_at": "", "round_wake": bool(round_wake), "helper_call_id": cid, "gen": gen, "drive_root": str(getattr(waiter, "canonical_root", "") or getattr(waiter, "drive_root", "") or ""), "task_id": str(getattr(waiter, "task_id", "") or "")}
        (waiter._unsettled_wait_exits if isinstance(getattr(waiter, "_unsettled_wait_exits", None), dict) else setattr(waiter, "_unsettled_wait_exits", {}) or waiter._unsettled_wait_exits)[wait_id] = meta
    def _clear() -> None:
        with waiter.lock: (getattr(waiter, "_unsettled_wait_exits", None) or {}).pop(wait_id, None); _drop_busy_wait(waiter, wait_id); _drop_busy_wait(getattr(waiter, "tool_context", None), wait_id)
    return _clear
def _reconcile_staged_unsettled(ctx: Any, *, waiter: Any = None) -> dict[str, list[dict]]:
    target = ctx if ctx is not None else waiter
    if target is None: return {}
    w = waiter if waiter is not None else _reconcile_waiter(ctx)
    with _reconcile_lock(w if w is not None else target):
        tid = threading.get_ident()
        if getattr(target, "_reconciling_unsettled_tid", None) == tid: return dict(getattr(target, "_unsettled_busy_entries", None) or {})
        sources = [b for b in (getattr(w, "_unsettled_wait_exits", None) if w is not None else None,
                               getattr(ctx, "_unsettled_wait_exits", None) if ctx is not None else None) if isinstance(b, dict) and b]
        if not sources:
            target._unsettled_busy_entries = {}
            if w is not None: w._unsettled_busy_entries = {}
            return {}
        busy_entries: dict[str, list[dict]] = {}
        target._reconciling_unsettled_tid = tid
        tok = _HELPER_CALL_KEYS.set(None)
        w_rows_cache: list[Any] = []
        try:
            for bucket in sources:
                for wid, item in list(bucket.items()):
                    if not isinstance(item, Mapping) or not item.get("from_settings"): continue
                    if w is not None and callable(getattr(w, "read_rows", None)):
                        if not w_rows_cache:
                            from ouroboros.store import StoreBusy
                            try: w_rows_cache.append((w.read_rows() or {}, False))
                            except StoreBusy: w_rows_cache.append((None, True))
                        canonical, busy = (None, True) if w_rows_cache[0][1] else (w_rows_cache[0][0].get(str(item.get("wait_id") or "")), False)
                    else: canonical, busy = _read_unsettled_row(w, item)
                    role, acting = str(item.get("role") or ""), bool(item.get("round_wake", True))
                    if busy:
                        if role and not item.get("_consumed"): busy_entries.setdefault(_carried_key(role, helper=not acting), []).append(dict(item))
                        continue
                    raw_route = item.get("route") or ("", False); route = (str(raw_route[0] or ""), bool(raw_route[1]))
                    ex = () if item.get("_consumed") else (_filter_invalidated_exclusions(ctx, _row_unapplied_exclusion(role, canonical, wait_id=str(item.get("wait_id") or wid))) if canonical is not None else ())
                    if ex and ctx is not None and (filtered := _filter_self_exclusion(role, route, acct := str(item.get("account_intent") or ""), ex)):
                        carry_excluded_pin(ctx, role, route, settings_pin(acct, (*route, acct), verified_retry=True, restore_none=bool(item.get("restore_none", False)), ignored_slot=filtered, acting_pin=acting), acting=acting, owner_id=str(item.get("helper_call_id") or ""), restored=bool(item.get("_restored", False)), fixed_gen=(int(item["gen"]) if isinstance(item.get("gen"), int) and item["gen"] > 0 else None))
                    if (ctx is not None or not ex) and (canonical is None or canonical.get("state") == "resolved"): bucket.pop(wid, None)
        finally:
            _HELPER_CALL_KEYS.reset(tok); target._reconciling_unsettled_tid = None
        target._unsettled_busy_entries = busy_entries
        if w is not None and w is not target: w._unsettled_busy_entries = dict(busy_entries)
        if ctx is not None and isinstance(hd_r := getattr(ctx, "_handover_dest", None), dict):
            act_r = (str(getattr(ctx, "active_model", "") or ""), bool(getattr(ctx, "active_use_local", False)))
            for r_k, hd_v in list(hd_r.items()):
                if r_k not in busy_entries and not _has_staged_unsettled_wait(ctx, r_k, waiter=w) and (not isinstance(hd_v, tuple) or len(hd_v) < 2 or not _same_route_dest(act_r, hd_v[0])): hd_r.pop(r_k, None)
        return busy_entries
def reconcile_dispatch_pin(context: Any, role: str, route: tuple[str, bool], account: Optional[str], *,
                           round_wake: bool = True, drain: bool = True, follow_settings: bool = True) -> Optional[str]:
    if drain: drain_owed_custody()
    if context is None or not role or _override_matches(context, role, route, account): return account
    was_prov, pin_scope = bool(getattr(account, "unsettled_provisional", False)), getattr(account, "acting_pin", None)
    tool_ctx, follow_s = getattr(context, "tool_context", None), bool(follow_settings and getattr(account, "follow_settings", True))
    with _reconcile_lock(context):
        acting = is_acting_round_call(role, round_wake=round_wake)
        has_pending = bool(getattr(context, "_pending_carried_excluded_pins", None))
        has_carried = bool(tool_ctx is not None and ((getattr(tool_ctx, "_carried_excluded_pins", None) or {}) or (getattr(tool_ctx, "_carried_role_exclusions", None) or {}) or _pruned_map(tool_ctx) or getattr(tool_ctx, "_pruned_wait_keys", None)))
        has_unsettled = bool((getattr(context, "_unsettled_wait_exits", None) or {}) or (getattr(context, "_unsettled_busy_entries", None) or {}) or (tool_ctx is not None and ((getattr(tool_ctx, "_unsettled_wait_exits", None) or {}) or (getattr(tool_ctx, "_unsettled_busy_entries", None) or {}))))
        if not (was_prov or has_pending or has_unsettled or has_carried or getattr(account, "ignored_slot", ())): return account
        if has_pending and tool_ctx is not None: _carried_table(tool_ctx, reconcile=False)
        busy = _reconcile_staged_unsettled(tool_ctx, waiter=context)
        from ouroboros.model_slots import kept_route_binding; from ouroboros.model_wait import ModelWaitInterrupted; from ouroboros.route_choice import ROUTE_MOVED_WAKE, live_route_scope
        if tool_ctx is not None:
            _scrub_carried_invalidations(tool_ctx)
            if (old_ig := getattr(account, "ignored_slot", ())) and (clean_ig := _filter_invalidated_exclusions(tool_ctx, old_ig)) != old_ig:
                if not clean_ig and getattr(account, "verified_retry", False): raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                account = _rewrap_pin(account, clean_ig)
        settings_derived = account is None or was_prov or getattr(account, "settings_binding", None) is not None or bool(getattr(account, "ignored_slot", ())) or bool(getattr(account, "verified_retry", False))
        from_settings_acct = account is None or was_prov or (not getattr(account, "unresolved_hold", False) and getattr(account, "settings_binding", None) is not None)
        use_acting = acting or _carried_key(role, helper=True) == role or (pin_scope is True)
        eff_role = _effective_followed_role(tool_ctx, role, role, acting=use_acting)
        fit_pin = _fitted_plan_pin(tool_ctx, role, route) if use_acting else None
        if was_prov and fit_pin is not None and str(account) != fit_pin:
            if tool_ctx is not None: tool_ctx._account_fit_drifted = True
            raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
        role_ig = carried_ignored_slot(tool_ctx, role, acting=use_acting, reconcile=False) if tool_ctx is not None else ()
        if tool_ctx is not None and settings_derived and account is not None and pin_is_excluded(role, route, account, role_ig): raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
        acting_ig = carried_ignored_slot(tool_ctx, role, acting=True, reconcile=False) if (tool_ctx is not None and not use_acting and pin_scope is None and follow_s and getattr(account, "ignored_slot", ())) else ()
        inherited_acting = bool(acting_ig and (set(exclusion_slots(account.ignored_slot)) & set(exclusion_slots(acting_ig))))
        if from_settings_acct and (b_list := busy.get(_carried_key(role, helper=not use_acting)) or (busy.get(role) if inherited_acting else None)):
            b_item, ambig = _pick_busy_item(b_list, route, fit_pin if account is None else account, allow_mismatch=inherited_acting and not was_prov and pin_scope is None)
            if b_item is not None:
                raw = b_item.get("route") or ("", False); item_route = (str(raw[0] or ""), bool(raw[1])); acct = str(b_item.get("account_intent") or "")
                if fit_pin is not None and acct != fit_pin:
                    if tool_ctx is not None: tool_ctx._account_fit_drifted = True
                    raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                if pin_is_excluded(role, item_route, acct, role_ig) or ((use_acting or inherited_acting) and _pin_retry_after_held(tool_ctx, item_route, acct)): raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                return settings_pin(acct, (*item_route, acct), restore_none=bool(b_item.get("restore_none", False)), unsettled_provisional=True, follow_settings=follow_s, acting_pin=use_acting or inherited_acting)
            if not ambig and (use_acting or inherited_acting) and (a_pin := adopted_fallback_pin(tool_ctx, role, route)) is not None and (fit_pin is None or a_pin == fit_pin) and not pin_is_excluded(role, route, a_pin, role_ig) and not _pin_retry_after_held(tool_ctx, route, a_pin):
                return settings_pin(a_pin, (*route, a_pin), restore_none=True, unsettled_provisional=True, follow_settings=follow_s, acting_pin=True)
            raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
        if tool_ctx is not None:
            carried = carried_excluded_pin(tool_ctx, role, route, acting=use_acting, pin=account, reconcile=False)
            if carried is not None and not pin_is_excluded(role, route, carried, role_ig) and exclusion_stands(carried, role) and from_settings_acct:
                if (account is None or str(carried) == str(account)) and (fit_pin is None or str(carried) == fit_pin):
                    out = carried if (account is None or was_prov or _slots_differ(getattr(carried, "ignored_slot", ()), getattr(account, "ignored_slot", ()))) else account
                    if use_acting and _pin_retry_after_held(tool_ctx, route, str(out)): raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                    if out is carried and getattr(carried, "follow_settings", True) != follow_s:
                        out = settings_pin(str(carried), getattr(carried, "settings_binding", None), verified_retry=bool(getattr(carried, "verified_retry", False)), restore_none=bool(getattr(carried, "restore_none", False)), ignored_slot=carried.ignored_slot, follow_settings=follow_s, acting_pin=use_acting)
                    return out
                if fit_pin is not None and (account is None or str(carried) == str(account)): tool_ctx._account_fit_drifted = True; raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
            if role_ig:
                with live_route_scope():
                    live = kept_route_binding(*route, eff_role)
                    excl_now = bool(live) and (slot_is_excluded(role, live, role_ig) or (eff_role != role and slot_is_excluded(eff_role, live, role_ig)) or _ignored_switch_stands(role, role_ig) or (eff_role != role and _ignored_switch_stands(eff_role, role_ig)))
                if excl_now and (account is None or (from_settings_acct and not was_prov and not getattr(account, "ignored_slot", ()) and str(account) == str(live[2]))): raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                if excl_now and was_prov and account is not None and not busy.get(_carried_key(role, helper=not use_acting)):
                    if use_acting and _pin_retry_after_held(tool_ctx, route, str(account)): raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                    if (merged_ig := _filter_self_exclusion(role, route, account, merge_exclusions(getattr(account, "ignored_slot", ()), role_ig))):
                        return settings_pin(str(account), (*route, str(account)), verified_retry=True, restore_none=bool(getattr(account, "restore_none", False)), ignored_slot=merged_ig, follow_settings=follow_s, acting_pin=use_acting)
    if was_prov:
        with live_route_scope():
            live = kept_route_binding(*route, eff_role)
            if not live or str(live[2]) != str(account):
                from ouroboros.llm_route_options import slot_foreign_account
                if not follow_s and slot_foreign_account(eff_role, str(route[0] or ""), bool(route[1]), any_dest=True):
                    merged_f = _filter_self_exclusion(role, route, account, merge_exclusions(getattr(account, "ignored_slot", ()), role_ig))
                    return settings_pin(str(account), (*route, str(account)), restore_none=bool(getattr(account, "restore_none", False)), ignored_slot=merged_f, follow_settings=False, acting_pin=use_acting)
                if use_acting and tool_ctx is not None: tool_ctx._account_fit_drifted = True
                raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
        if pin_is_excluded(role, route, live[2], role_ig) or (use_acting and _pin_retry_after_held(tool_ctx, route, str(live[2]))): raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
        merged_l = _filter_self_exclusion(role, route, live[2], merge_exclusions(getattr(account, "ignored_slot", ()), role_ig))
        return settings_pin(live[2], live, restore_none=bool(getattr(account, "restore_none", False)), ignored_slot=merged_l, follow_settings=follow_s, acting_pin=use_acting)
    return account
def watch_guard_slot(waiter: Any, wait_id: str, role: str, ignored_slot: tuple, *, from_settings: bool = False) -> tuple[tuple, bool]:
    from ouroboros.llm_route_options import _main_save_slot_from_row, _read_canonical_row
    row, busy = _read_canonical_row(waiter, wait_id)
    if busy: return (), True
    extra = ()
    if row and waiter._owns_wait(row) and row.get("state") == "waiting":
        if role == "main": extra = _main_save_slot_from_row(row)
        if _switch_may_be_saved(row, owed := row.get("pending_action")) and row.get("saved_request_id") != owed.get("request_id"): extra = merge_exclusions(extra, _switch_slot_from_row(role, row, owed))
    carried_ex, c_busy = carried_wait_exclusions(waiter, role, from_settings=from_settings)
    return ((), True) if c_busy else (_filter_invalidated_exclusions(getattr(waiter, "tool_context", None), merge_exclusions(extra, carried_ex, ignored_slot), check_live=False), False)
from ouroboros.llm_claudexor_inputs import round_rebind_account_kwargs as round_rebind_account_kwargs  # noqa: E402
from ouroboros.llm_helper_window import (isolate_preview_exclusions as isolate_preview_exclusions, mark_consumed_unsettled_waits as mark_consumed_unsettled_waits, resolve_wait_exit as resolve_wait_exit, restore_carried_excluded_pins as restore_carried_excluded_pins, restore_route_exclusions as restore_route_exclusions, restore_waiter_exclusions as restore_waiter_exclusions, serialize_carried_excluded_pins as serialize_carried_excluded_pins, serialize_waiter_exclusions as serialize_waiter_exclusions, validate_wait_entry_fallback as validate_wait_entry_fallback)  # noqa: E402
