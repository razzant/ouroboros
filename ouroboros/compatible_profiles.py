"""The named OpenAI-compatible profiles and their shared key-to-endpoint binding."""
from __future__ import annotations

from collections.abc import Mapping
import contextlib
import contextvars
import copy
import functools
import pathlib
from typing import Any, Optional
import weakref

from ouroboros import hopscotch, kimi_code, kimi_payg, qwencloud

KIND = "openai-compatible"
_ADDRESSES = {qwencloud.PROFILE: qwencloud.qwencloud_address, kimi_code.PROFILE: kimi_code.kimi_code_address,
              kimi_payg.PROFILE: kimi_payg.kimi_payg_address, hopscotch.PROFILE: hopscotch.hopscotch_address}
_ADDRESS_ERRORS = {
    qwencloud.PROFILE: qwencloud.invalid_address_message(),
    kimi_code.PROFILE: f"Kimi Code needs its membership Base URL, {kimi_code.BASE_URL}",
    kimi_payg.PROFILE: f"Kimi Open Platform needs its pay-as-you-go Base URL, {kimi_payg.BASE_URL}",
    hopscotch.PROFILE: f"Hopscotch needs its own Base URL, {hopscotch.BASE_URL}",
}


def profile_error(word: object) -> str:
    return ("" if isinstance(word, str) and (not word.strip() or word.strip().lower() in _ADDRESSES)
            else f"profile must be {', '.join(_ADDRESSES)}")


def profile_of(row: Mapping | None) -> str:
    if not row or str(row.get("kind") or row.get("provider") or "").strip() != KIND:
        return ""
    name = str(row.get("profile") or "").strip().lower()
    return name if name in _ADDRESSES else ""


def profile_address(profile: str, base_url: object) -> str:
    return _ADDRESSES[profile](base_url)


def endpoint_refusal(profile: str) -> str:
    return f"not_a_{profile.replace('-', '_')}_endpoint"


def row_error(row: Mapping) -> str:
    if error := profile_error(row.get("profile", "")):
        return error
    profile = profile_of(row)
    if profile and not profile_address(profile, row.get("base_url")):
        return _ADDRESS_ERRORS[profile]
    return ""


def canonical_row(row: Mapping) -> dict:
    if profile := profile_of(row):
        return {**row, "profile": profile, "base_url": profile_address(profile, row.get("base_url"))}
    return {key: value for key, value in row.items() if key != "profile"}


def key_move_profile(before: Mapping | None, after: Mapping | None) -> str:
    """Profile whose saved key would cross a profile/endpoint change, or ''."""
    old, new = profile_of(before), profile_of(after)
    if old != new:
        return old or new
    if not old:
        return ""
    address = profile_address(new, after.get("base_url"))
    return old if address and address != profile_address(old, before.get("base_url")) else ""


def target_profile(provider: str, get, connection: str) -> dict:
    profile = profile_of({"kind": provider, "profile": get("profile", "")}) if connection else ""
    if not profile:
        return {}
    url = get("base_url", "")
    if not url or profile_address(profile, url) != url:
        from ouroboros.llm_attempt import ConnectionUnavailable

        raise ConnectionUnavailable(f"{KIND}@{connection}", endpoint_refusal(profile))
    target = {"profile": profile, "follow_redirects": False}
    if profile == kimi_code.PROFILE:
        from ouroboros.net_transport import ouroboros_client_headers

        target.update(default_headers=ouroboros_client_headers())
    return target


# --- Subscription pin provenance and per-role exclusion ownership (shared across D01/D02/D03/D09/D12) ---


class _SettingsBindingPin(str):
    """An account pin carrying optional Settings provenance, one-shot ``verified_retry``, ignored slot(s), or hold guard."""

    __slots__ = ("settings_binding", "verified_retry", "restore_none", "ignored_slot", "unresolved_hold", "unsettled_provisional")

    def __new__(cls, pin: str, binding: tuple[str, bool, str] | None, verified_retry: bool = False,
                restore_none: bool = False, ignored_slot: tuple = (), unresolved_hold: bool = False,
                unsettled_provisional: bool = False):
        obj = super().__new__(cls, str(pin or ""))
        obj.settings_binding = (
            (str(binding[0] or ""), bool(binding[1]), str(binding[2] or "")) if binding is not None else None
        )
        obj.verified_retry = bool(verified_retry)
        obj.restore_none = bool(restore_none)
        obj.ignored_slot = tuple(ignored_slot or ())
        obj.unresolved_hold = bool(unresolved_hold)
        obj.unsettled_provisional = bool(unsettled_provisional)
        return obj

    def __deepcopy__(self, _memo):
        return self


def settings_pin(pin: Optional[str], binding: tuple[str, bool, str] | None, *, verified_retry: bool = False,
                 restore_none: bool = False, ignored_slot: tuple = (), unresolved_hold: bool = False,
                 unsettled_provisional: bool = False) -> Optional[str]:
    """Wrap an account pin with optional Settings provenance and/or one-shot ``verified_retry`` flag."""
    if pin is None:
        return None
    return _SettingsBindingPin(str(pin), binding, verified_retry, restore_none, ignored_slot, unresolved_hold, unsettled_provisional)


def _same_route_dest(a: tuple, b: tuple) -> bool:
    """Whether two ``(model, use_local, ...)`` tuples denote the same canonical destination."""
    if len(a) < 2 or len(b) < 2:
        return not a and not b
    from ouroboros.failure_classification import retry_route

    return bool(a[1]) == bool(b[1]) and retry_route(a[0], bool(a[1])) == retry_route(b[0], bool(b[1]))


def same_route_binding(a: tuple, b: tuple) -> bool:
    """Whether two ``(model, use_local, account)`` bindings denote the same canonical destination and exact account."""
    if not a or not b:
        return not a and not b
    return _same_route_dest(a, b) and str(a[2]) == str(b[2])


def exclusion_slots(ignored_slot: tuple) -> tuple[tuple, ...]:
    """Normalize a single excluded slot tuple or a tuple of multiple excluded slot tuples into a tuple of slots."""
    if not ignored_slot:
        return ()
    if isinstance(ignored_slot[0], str):
        return (tuple(ignored_slot),)
    return tuple(tuple(item) for item in ignored_slot if item and isinstance(item[0], str))


def merge_exclusions(*items: tuple) -> tuple:
    """Combine excluded slots without discarding prior exclusions; keep flat shape for 0 or 1 slot."""
    from ouroboros.failure_classification import retry_route

    out: list[tuple] = []
    seen: set = set()
    for raw in items:
        for slot in exclusion_slots(raw):
            if len(slot) < 4:
                continue
            key = (slot[0], bool(slot[2]), retry_route(slot[1], bool(slot[2])), str(slot[3]),
                   slot[4] if len(slot) == 5 else None)
            if key not in seen:
                seen.add(key)
                out.append(slot)
    if not out:
        return ()
    return out[0] if len(out) == 1 else tuple(out)


def _exclusion_role(ignored_slot: tuple, default_role: str) -> str:
    slots = exclusion_slots(ignored_slot)
    return (slots[0][0] if slots else default_role) or default_role


def slot_is_excluded(slot_role: str, current: tuple, ignored_slot: tuple) -> bool:
    """Whether ``current`` matches any excluded slot binding for ``slot_role``."""
    return bool(current) and any(
        item[0] == slot_role and same_route_binding(current, item[1:4])
        for item in exclusion_slots(ignored_slot))


def _one_ignored_switch_stands(watched_role: str, item: tuple) -> bool:
    if not item or item[0] != watched_role:
        return False
    if watched_role.startswith("fallback:"):
        from ouroboros.route_choice import _fallback_watch_state
        idx = int(watched_role.split(":", 1)[1])
        fb = _fallback_watch_state()
        if idx >= len(fb) or not (_same_route_dest(fb[idx][0], item[1:3]) and fb[idx][0][2] == item[3]):
            return False
        if len(item) == 5:
            now_conn, saved_conn = fb[idx][1], item[4]
            return now_conn == saved_conn or (now_conn is not None and saved_conn == ("", now_conn[1]))
        return True
    from ouroboros.route_choice import _slot_role_binding
    live = _slot_role_binding(watched_role)
    return bool(live) and _same_route_dest(live, item[1:3]) and live[2] == item[3]


def _ignored_switch_stands(watched_role: str, ignored_slot: tuple) -> bool:
    """Whether any excluded unapplied switch on ``watched_role`` is still the exact value in Settings."""
    return any(_one_ignored_switch_stands(watched_role, item) for item in exclusion_slots(ignored_slot))


def exclusion_stands(pin: Any, role: str) -> bool:
    """Whether ``pin`` carries at least one exclusion whose exact binding currently stands in Settings."""
    slots = exclusion_slots(getattr(pin, "ignored_slot", ()))
    if not slots:
        return False
    from ouroboros.route_choice import live_route_scope

    with live_route_scope():
        return any(_one_ignored_switch_stands(item[0] or role, item) for item in slots)


_ACTING_FORCED_CALL: contextvars.ContextVar[tuple[bool, bool, Any]] = contextvars.ContextVar(
    "acting_forced_call", default=(False, False, None))


@contextlib.contextmanager
def acting_forced_call_scope(*, defer_clear: bool = False, ctx: Any = None):
    """Mark an active forced-finalization dispatch (and its context) so helpers never clear it and nested retries honor holds."""
    _outer_forced, outer_defer, outer_ctx = _ACTING_FORCED_CALL.get()
    token = _ACTING_FORCED_CALL.set((True, bool(defer_clear or outer_defer), ctx if ctx is not None else outer_ctx))
    try:
        yield
    finally:
        _ACTING_FORCED_CALL.reset(token)


def is_acting_forced_call() -> bool:
    return _ACTING_FORCED_CALL.get()[0]


def forced_clear_deferred() -> bool:
    return _ACTING_FORCED_CALL.get()[1]


def active_forced_context() -> Any:
    return _ACTING_FORCED_CALL.get()[2]


def is_acting_round_call(role: str, *, round_wake: bool | None = None) -> bool:
    """Whether this call is an acting round or forced finalization (never an independent helper call)."""
    if is_acting_forced_call():
        return True
    from ouroboros.model_wait import _REPREPARE

    return bool(round_wake if round_wake is not None else ((_REPREPARE.get() or {}).get(role) or (0, 0, 0))[2])


def _carried_key(role: str, *, helper: bool = False) -> str:
    if not helper:
        return role
    from ouroboros.route_choice import _HELPER_SLOT_ROLES

    return f"helper:{role}" if (role in _HELPER_SLOT_ROLES or role == "heavy") else role


def _carried_table(ctx: Any) -> dict:
    if ctx is not None:
        waiter = getattr(ctx, "model_wait_context", None)
        pending = getattr(waiter, "_pending_carried_excluded_pins", None) if waiter is not None else None
        if isinstance(pending, Mapping) and pending:
            waiter._pending_carried_excluded_pins = None
            restore_carried_excluded_pins(ctx, pending)
        _reconcile_staged_unsettled(ctx)
    table = getattr(ctx, "_carried_excluded_pins", None)
    return table if isinstance(table, dict) else {}


def _filter_self_exclusion(role: str, route: tuple, pin: Any, ignored_slot: tuple) -> tuple:
    """Drop any unapplied-switch slot matching the call's own pre-wait binding (including unchanged API connection)."""
    if not role or not ignored_slot:
        return ignored_slot
    cur, conn = (str(route[0] or ""), bool(route[1]), str(pin or "")), None
    if any(len(s) >= 5 and s[4] is not None and s[0] == role and same_route_binding(cur, s[1:4]) for s in exclusion_slots(ignored_slot)):
        from ouroboros.route_choice import api_connection_watch_state
        conn = api_connection_watch_state(cur[0], cur[1])
    return merge_exclusions(*(s for s in exclusion_slots(ignored_slot)
                              if not (s[0] == role and same_route_binding(cur, s[1:4])
                                      and (len(s) < 5 or s[4] is None or s[4] == conn
                                           or (conn is not None and s[4] == ("", conn[1]))))))


def carry_excluded_pin(ctx: Any, role: str, route: tuple, pin: Any, *, acting: bool = True) -> None:
    """Carry a role's active exclusion pin across same-round redials, recovery, and forced sends."""
    if ctx is None or not role or not getattr(pin, "ignored_slot", ()):
        return
    table = _carried_table(ctx)
    if getattr(ctx, "_carried_excluded_pins", None) is not table or not isinstance(getattr(ctx, "_carried_excluded_pins", None), dict):
        table = dict(table)
        ctx._carried_excluded_pins = table
    key = _carried_key(role, helper=not acting)
    existing = table.get(key)
    merged_ignored = getattr(pin, "ignored_slot", ())
    if existing and _same_route_dest(existing[0], route):
        merged_ignored = merge_exclusions(merged_ignored, getattr(existing[1], "ignored_slot", ()))
    merged_ignored = _filter_self_exclusion(role, route, pin, merged_ignored)
    if not merged_ignored:
        return
    binding = getattr(pin, "settings_binding", None) or (str(route[0] or ""), bool(route[1]), str(pin or ""))
    carried = settings_pin(
        str(pin or ""), binding, verified_retry=True, restore_none=bool(getattr(pin, "restore_none", False)),
        ignored_slot=merged_ignored, unresolved_hold=False)
    table[key] = ((str(route[0] or ""), bool(route[1])), carried)


def carry_held_exclusion(ctx: Any, role: str, binding: tuple, account: Any, carry_pin: Any = None) -> None:
    """Preserve exclusion provenance onto ``ctx`` when ``unheld_account`` interrupts a held route."""
    src = account if getattr(account, "ignored_slot", ()) else carry_pin
    if ctx is None or not getattr(src, "ignored_slot", ()):
        return
    pin = (account if account is src else settings_pin(
        binding[2], binding, restore_none=bool(getattr(src, "restore_none", False)),
        ignored_slot=getattr(src, "ignored_slot", ())))
    carry_excluded_pin(ctx, role, binding[:2], pin)


def carried_excluded_pin(ctx: Any, role: str, route: tuple) -> Optional[str]:
    """Return ``ctx``'s carried acting-round exclusion pin if it matches ``(role, route)``, else ``None``."""
    entry = _carried_table(ctx).get(role)
    if not entry or not _same_route_dest(entry[0], route):
        return None
    return entry[1]


def carried_ignored_slot(ctx: Any, role: str = "") -> tuple:
    """Return acting-round excluded slot(s) carried on ``ctx`` (optionally filtered to ``role``)."""
    entries = [val for key, val in _carried_table(ctx).items() if not str(key).startswith("helper:")]
    if not entries:
        return ()
    if not role:
        return merge_exclusions(*(getattr(pin, "ignored_slot", ()) for _, pin in entries))
    return merge_exclusions(*(
        item for _, pin in entries for item in exclusion_slots(getattr(pin, "ignored_slot", ()))
        if item[0] == role))


def pin_is_excluded(role: str, route: tuple, pin: Any, ignored_slot: tuple = ()) -> bool:
    """Whether ``pin`` on ``(role, route)`` matches any excluded slot in ``pin.ignored_slot`` or ``ignored_slot``."""
    if pin is None:
        return False
    slots = merge_exclusions(getattr(pin, "ignored_slot", ()), ignored_slot)
    return bool(slots) and slot_is_excluded(role, (str(route[0] or ""), bool(route[1]), str(pin)), slots)


def unsettled_provisional_pin(ctx: Any, role: str, route: tuple, *, acting: bool = True) -> Optional[str]:
    """While an unsettled ``from_settings`` wait for ``role`` hits ``StoreBusy``, hold its pre-wait pin provisionally."""
    if ctx is None or not role:
        return None
    item = _reconcile_staged_unsettled(ctx).get(_carried_key(role, helper=not acting))
    if not isinstance(item, Mapping):
        return None
    raw = item.get("route") or ("", False)
    item_route = (str(raw[0] or ""), bool(raw[1]))
    if not _same_route_dest(item_route, route):
        return None
    acct = str(item.get("account_intent") or "")
    return settings_pin(acct, (*item_route, acct), restore_none=bool(item.get("restore_none", False)), unsettled_provisional=True)


def standing_carried_pin(ctx: Any, role: str, route: tuple) -> Optional[str]:
    """Return ``ctx``'s standing carried exclusion pin for ``(role, route)``, or provisional pin while StoreBusy."""
    pin = carried_excluded_pin(ctx, role, route)
    if pin is not None and not pin_is_excluded(role, route, pin) and exclusion_stands(pin, role):
        return pin
    return unsettled_provisional_pin(ctx, role, route)


def carried_fallback_route(ctx: Any, role: str) -> tuple[str, bool, Any] | None:
    """Return ``(model, use_local, pin)`` for an excluded role (or StoreBusy unsettled wait) whose protection stands."""
    entry = _carried_table(ctx).get(role)
    if entry and not pin_is_excluded(role, entry[0], entry[1]) and exclusion_stands(entry[1], role):
        return (entry[0][0], entry[0][1], entry[1])
    if (item := (getattr(ctx, "_unsettled_busy_entries", None) or {}).get(role)):
        raw = item.get("route") or ("", False)
        route = (str(raw[0] or ""), bool(raw[1]))
        if (prov := unsettled_provisional_pin(ctx, role, route)) is not None:
            return (route[0], route[1], prov)
    return None


def clear_carried_excluded_pin(ctx: Any, role: str = "", *, helper: bool = False) -> None:
    """Clear ``ctx``'s carried exclusion pin (helper-scoped when ``helper=True``; all acting keys when ``role`` is empty)."""
    if ctx is None:
        return
    table = _carried_table(ctx)
    if not table:
        return
    if role:
        table.pop(_carried_key(role, helper=helper), None)
    elif helper:
        for key in [k for k in table if str(k).startswith("helper:")]:
            table.pop(key, None)
    else:
        for key in [k for k in table if not str(k).startswith("helper:")]:
            table.pop(key, None)


def followed_billing_role(ctx: Any, followed: str) -> str:
    """Preserve the task's admitted primary billing role (e.g. a following supervisor's) when following a Settings move."""
    primary = getattr(ctx, "primary_route", None)
    role = str(primary.get("role") or "") if isinstance(primary, Mapping) else ""
    if role and not role.startswith("fallback:"):
        return role
    from ouroboros.supervisor_route import supervisor_binding

    _, sup_role = supervisor_binding({"task_metadata": getattr(ctx, "task_metadata", {}) or {}})
    return sup_role or followed


def clear_followed_exclusion(ctx: Any, followed: str) -> None:
    """Clear exclusions for a followed Settings role and its admitted primary billing role without touching fallbacks."""
    clear_carried_excluded_pin(ctx, followed)
    billing = followed_billing_role(ctx, followed)
    if billing and billing != followed:
        clear_carried_excluded_pin(ctx, billing)


def carry_followed_move_exclusion(ctx: Any, followed: str, target: tuple[str, bool], *,
                                  extra_ignored: tuple = ()) -> bool:
    """Inside an active ``live_route_scope``, validate a followed Settings move against standing exclusions and carry
    them onto the moved route until reply acceptance or explicit owner decision. Returns False if ``target`` is excluded."""
    billing = followed_billing_role(ctx, followed)
    saved_ignored = merge_exclusions(extra_ignored, carried_ignored_slot(ctx, followed), carried_ignored_slot(ctx, billing))
    if not saved_ignored:
        return True
    from ouroboros.model_slots import kept_route_binding, prepared_model_binding
    from ouroboros.model_wait import current_model_wait

    waiter = getattr(ctx, "model_wait_context", None) or current_model_wait()
    overrides = waiter.overrides if waiter is not None else None
    lookup_role = followed or billing or "main"
    _, bound_acct = prepared_model_binding(
        {"model_role": billing or lookup_role, "task_metadata": getattr(ctx, "task_metadata", {}) or {}},
        overrides=overrides, send_route=target)
    eff_over = {**(overrides or {}), lookup_role: {"model_account_override": bound_acct}} if bound_acct is not None else overrides
    live = kept_route_binding(*target, lookup_role, overrides=eff_over)
    if live and (slot_is_excluded(lookup_role, live, saved_ignored) or (billing and slot_is_excluded(billing, live, saved_ignored))):
        return False
    if live:
        clear_followed_exclusion(ctx, followed)
        rebound_pin = settings_pin(live[2], live, verified_retry=True, restore_none=True, ignored_slot=saved_ignored)
        carry_excluded_pin(ctx, billing or lookup_role, target, rebound_pin, acting=True)
    return True


def route_choice_excluded(ctx: Any, role: str) -> bool:
    """Whether ``role``'s live Settings value is excluded or held by an unreadable StoreBusy unsettled wait."""
    return bool(role) and (_ignored_switch_stands(role, carried_ignored_slot(ctx, role))
                           or role in (getattr(ctx, "_unsettled_busy_entries", None) or {}))


def resolve_carried_wrapup_account(owner: Any, role: str, route: tuple, account: Optional[str],
                                   overrides: dict | None) -> Optional[str]:
    """Apply ``owner``'s carried exclusion metadata (or StoreBusy provisional hold) inside ``live_route_scope``."""
    if owner is None or role in (overrides or {}):
        return account
    from ouroboros.model_slots import kept_route_binding
    from ouroboros.route_choice import live_route_scope

    with live_route_scope():
        carried = carried_excluded_pin(owner, role, route)
        if carried is not None and not pin_is_excluded(role, route, carried) and exclusion_stands(carried, role):
            return carried
        if (prov := unsettled_provisional_pin(owner, role, route)) is not None:
            return prov
        role_ignored = getattr(carried, "ignored_slot", ()) if carried is not None else carried_ignored_slot(owner, role)
        if not role_ignored or (account is not None and getattr(account, "ignored_slot", ())):
            return account
        live = kept_route_binding(*route, role, overrides={role: {"model_account_override": account}} if account is not None else overrides)
        if live and not slot_is_excluded(role, live, role_ignored):
            return settings_pin(live[2], live, restore_none=True if carried is None else bool(getattr(carried, "restore_none", False)),
                                ignored_slot=role_ignored)
        return carried if carried is not None and not pin_is_excluded(role, route, carried) else account


def forced_plan_account_matches(plan: Any, owner: Any, ctx: Any) -> bool:
    """Whether ``plan``'s bound subscription account matches the forced call's effective account."""
    if bool(getattr(ctx, "active_use_local", False)) or not hasattr(plan, "account_pin"):
        return True
    from ouroboros.provider_models import provider_for_model

    model = str(getattr(ctx, "active_model", "") or "")
    if str(getattr(plan, "provider", "") or "") != "claudexor" and provider_for_model(model, use_local=False) != "claudexor":
        return True
    from ouroboros.model_slots import kept_route_binding
    from ouroboros.model_wait import current_model_wait
    from ouroboros.route_choice import live_route_scope
    from ouroboros.task_pacing import forced_fit_binding

    waiter = getattr(owner, "model_wait_context", None) or current_model_wait()
    overrides = waiter.overrides if waiter is not None else None
    with live_route_scope():
        role, account = forced_fit_binding(owner, ctx, plan)
        if account is not None:
            eff_over = {**(overrides or {}), role: {"model_account_override": str(account)}}
            binding = kept_route_binding(model, False, role, overrides=eff_over)
        else:
            binding = kept_route_binding(model, False, role, overrides=overrides)
        expected = binding[2] if binding else ""
    return str(getattr(plan, "account_pin", "") or "") == expected


def rebind_forced_on_wake(ctx: Any, tools_ctx: Any, error: Any, *, rebind_route_fn: Any) -> bool:
    """Rebind forced-finalization context on a route-movement/owner-model wake; return False if no progress is possible."""
    from ouroboros import owner_model, route_choice
    from ouroboros.loop_routes import working_messages_on_model_switch
    from ouroboros.model_slots import acting_model_role, kept_route_binding

    prev_model, prev_local = str(getattr(ctx, "active_model", "") or ""), bool(getattr(ctx, "active_use_local", False))
    plan_before = getattr(tools_ctx, "context_fit_plan", None) if tools_ctx is not None else None
    prev_pin = str(getattr(plan_before, "account_pin", "") or "") if plan_before is not None else ""
    prev_role = acting_model_role(tools_ctx, model_role=getattr(ctx, "model_role", ""))
    followed = route_choice.follows(getattr(tools_ctx, "route_choice", None)) if tools_ctx is not None else ""
    saved_ignored = (merge_exclusions(carried_ignored_slot(tools_ctx, prev_role), carried_ignored_slot(tools_ctx, followed))
                     if tools_ctx is not None and error.control_reason != "owner_model" else ())
    target, new_role = None, None
    with route_choice.live_route_scope():
        if (helper := getattr(error, "helper_rebind", None)) and (str(helper[0] or ""), bool(helper[1])) != (prev_model, prev_local):
            cand = (str(helper[0] or ""), bool(helper[1]))
            if tools_ctx is None or carry_followed_move_exclusion(tools_ctx, prev_role or followed, cand, extra_ignored=saved_ignored):
                target = cand
        elif error.control_reason == "owner_model" and tools_ctx is not None:
            owner_model.restore_current(tools_ctx)
            if getattr(tools_ctx, "active_model_override", None):
                target = (str(tools_ctx.active_model_override), bool(getattr(tools_ctx, "active_use_local_override", False)))
                tools_ctx.active_model_override = tools_ctx.active_use_local_override = None
                if getattr(tools_ctx, "active_role_override", None):
                    new_role, tools_ctx.active_role_override = tools_ctx.active_role_override, None
        elif tools_ctx is not None:
            current = route_choice.round_route(tools_ctx, getattr(ctx, "llm", None), (prev_model, prev_local))
            if current is None and followed and not route_choice_excluded(tools_ctx, followed):
                live_target = route_choice.following_route(followed, getattr(ctx, "llm", None))
                if (str(live_target[0] or ""), bool(live_target[1])) != (prev_model, prev_local):
                    if carry_followed_move_exclusion(tools_ctx, followed, (str(live_target[0] or ""), bool(live_target[1])), extra_ignored=saved_ignored):
                        tools_ctx._route_binding = live_target
                        current = live_target
            if current is not None and (str(current[0] or ""), bool(current[1])) != (prev_model, prev_local):
                target, new_role = (str(current[0] or ""), bool(current[1])), followed_billing_role(tools_ctx, followed)
    if target is not None:
        ctx.active_model, ctx.active_use_local = target
        if tools_ctx is not None:
            tools_ctx.active_model, tools_ctx.active_use_local = target
            tools_ctx._forced_physical_context = None
        if new_role and new_role != prev_role:
            ctx.model_role = new_role
            if tools_ctx is not None and getattr(tools_ctx, "_restored_context_model_role", ""):
                tools_ctx._restored_context_model_role = new_role
        if target[0] != prev_model:
            ctx.messages[:] = working_messages_on_model_switch(
                ctx.messages, prev_model, target[0],
                source_target=(getattr(ctx, "drive_root", None), getattr(ctx, "task_id", "")))
        rebind_route_fn(ctx)
        return True
    if tools_ctx is not None and plan_before is not None:
        tools_ctx._forced_physical_context = None
        rebind_route_fn(ctx)
        plan_after = getattr(tools_ctx, "context_fit_plan", None)
        after_pin = str(getattr(plan_after, "account_pin", "") or "") if plan_after is not None else ""
        if after_pin != prev_pin:
            return True
    cause = getattr(error, "previous_error", None) or getattr(error, "cause", None)
    refused_route = getattr(error, "model_role_route", None) or getattr(cause, "model_role_route", None) or {}
    if (cause is not None or refused_route) and tools_ctx is not None:
        role_now = prev_role or followed or "main"
        lookup_now = followed or role_now
        refused_pin = str(refused_route.get("credential_profile_id") or "")
        with route_choice.live_route_scope():
            live_now = kept_route_binding(prev_model, prev_local, lookup_now)
            excluded_now = bool(saved_ignored and live_now and (
                slot_is_excluded(lookup_now, live_now, saved_ignored) or slot_is_excluded(role_now, live_now, saved_ignored)))
        if live_now and live_now[2] != refused_pin and not excluded_now:
            tools_ctx._forced_physical_context = None
            return True
    return False


def _switch_may_be_saved(row: Mapping, owed: Any) -> bool:
    """Whether a pending Switch on ``row`` is saved or armed-and-potentially-committed to Settings (receipt rollback)."""
    if not isinstance(owed, Mapping) or owed.get("action") != "switch":
        return False
    req_id = owed.get("request_id")
    if not req_id or row.get("applied_request_id") == req_id:
        return False
    if row.get("saved_request_id") == req_id:
        return True
    return bool(owed.get("persist_role")) and row.get("_settings_unwritten_request_id") != req_id


def _switch_slot_from_row(role: str, row: Mapping, owed: Mapping) -> tuple:
    """Build the excluded slot tuple for a saved or armed-rollback Switch row."""
    from ouroboros.model_slots import saved_model_role_binding

    base = (role, *saved_model_role_binding(role, owed["model"], owed["use_local"], owed["credential_profile_id"]))
    if row.get("saved_request_id") == owed.get("request_id") or row.get("_saved_fallback_connection"):
        return (*base, tuple(row.get("_saved_fallback_connection") or ()) or None)
    return base


def _serialize_slot_list(ignored_slot: tuple) -> list:
    return [([str(s[0]), str(s[1]), bool(s[2]), str(s[3]), list(s[4]) if s[4] is not None else None]
             if len(s) == 5 else [str(s[0]), str(s[1]), bool(s[2]), str(s[3])]) for s in exclusion_slots(ignored_slot)]


def _deserialize_slot_list(raw_slots: Any) -> tuple:
    rebuilt: list[tuple] = []
    for s in raw_slots or ():
        if not isinstance(s, (list, tuple)) or len(s) < 4: continue
        rebuilt.append((str(s[0]), str(s[1]), bool(s[2]), str(s[3]), tuple(s[4]) if isinstance(s[4], (list, tuple)) else None)
                       if len(s) == 5 else (str(s[0]), str(s[1]), bool(s[2]), str(s[3])))
    return merge_exclusions(*rebuilt)


def _row_unapplied_exclusion(role: str, canonical: Any) -> tuple:
    """Extract unapplied Switch (including armed receipt rollback), Main save-marker, or settled exclusion from a row."""
    if not isinstance(canonical, Mapping):
        return ()
    slots: list[tuple] = [_deserialize_slot_list(saved_ex)] if (saved_ex := canonical.get("_unapplied_exclusion")) else []
    owed = canonical.get("pending_action")
    if _switch_may_be_saved(canonical, owed):
        slots.append(_switch_slot_from_row(role, canonical, owed))
    if role == "main":
        from ouroboros.llm_route_options import _main_save_slot_from_row
        slots.append(_main_save_slot_from_row(canonical))
    return merge_exclusions(*slots)


def publish_wait_entry(waiter: Any, row: dict, check_control: Any) -> None:
    """Publish initial wait card; on transient ``StoreBusy``, poll controls and retry instead of escaping ``task_ended``."""
    import time
    from ouroboros import config, llm_route_options

    while llm_route_options.publish_unless_busy(waiter._publish, row)[1]:
        check_control()
        time.sleep(config.CLAUDEXOR_MODEL_POLL_INTERVAL_SEC)


def _read_unsettled_row(waiter: Any, item: Mapping) -> tuple[dict | None, bool]:
    from ouroboros.store import StoreBusy
    wait_id = str(item.get("wait_id") or "")
    if not wait_id:
        return None, False
    try:
        if waiter is not None and callable(getattr(waiter, "read_rows", None)):
            return (waiter.read_rows() or {}).get(wait_id), False
        root, task_id = str(item.get("drive_root") or ""), str(item.get("task_id") or "")
        if root and task_id:
            from ouroboros.model_wait import read_waits
            return (read_waits(pathlib.Path(root), task_id) or {}).get(wait_id), False
    except StoreBusy:
        return None, True
    return None, False


def drain_owed_custody() -> None:
    """Service owed local-custody writes (including deferred quota-wait settlements) during active execution."""
    from ouroboros import custody_owed
    if custody_owed.pending():
        custody_owed.drain()


def _reconcile_staged_unsettled(ctx: Any, *, waiter: Any = None) -> dict[str, dict]:
    """Reconcile unsettled wait exits onto ``ctx._carried_excluded_pins``; return busy-keyed unsettled entries."""
    target = ctx if ctx is not None else waiter
    if target is None:
        return {}
    if getattr(target, "_reconciling_unsettled", False):
        return dict(getattr(target, "_unsettled_busy_entries", None) or {})
    w = waiter if waiter is not None else getattr(ctx, "model_wait_context", None)
    sources = [b for b in (getattr(w, "_unsettled_wait_exits", None) if w is not None else None,
                           getattr(ctx, "_unsettled_wait_exits", None) if ctx is not None else None) if isinstance(b, dict) and b]
    if not sources:
        target._unsettled_busy_entries = {}
        return {}
    busy_entries: dict[str, dict] = {}
    target._reconciling_unsettled = True
    try:
        for bucket in sources:
            for wid, item in list(bucket.items()):
                if not isinstance(item, Mapping) or not item.get("from_settings"):
                    continue
                canonical, busy = _read_unsettled_row(w, item)
                role, acting = str(item.get("role") or ""), bool(item.get("round_wake", True))
                if busy:
                    if role: busy_entries[_carried_key(role, helper=not acting)] = dict(item)
                    continue
                raw_route = item.get("route") or ("", False)
                route = (str(raw_route[0] or ""), bool(raw_route[1]))
                ex = _row_unapplied_exclusion(role, canonical) if canonical is not None else ()
                if ex and ctx is not None:
                    acct = str(item.get("account_intent") or "")
                    if filtered := _filter_self_exclusion(role, route, acct, ex):
                        pin = settings_pin(acct, (*route, acct), verified_retry=True,
                                           restore_none=bool(item.get("restore_none", False)), ignored_slot=filtered)
                        carry_excluded_pin(ctx, role, route, pin, acting=acting)
                if (ctx is not None or not ex) and (canonical is None or canonical.get("state") == "resolved"
                                                    or (ctx is not None and bucket is getattr(ctx, "_unsettled_wait_exits", None))):
                    bucket.pop(wid, None)
    finally:
        target._reconciling_unsettled = False
    target._unsettled_busy_entries = busy_entries
    return busy_entries


def reconcile_dispatch_pin(context: Any, role: str, route: tuple[str, bool], account: Optional[str], *,
                           round_wake: bool = True, drain: bool = True) -> Optional[str]:
    """Drain owed settlements and reconcile unsettled StoreBusy waits before physical dispatch."""
    if drain:
        drain_owed_custody()
    if context is None or not role or role in (getattr(context, "overrides", None) or {}):
        return account
    tool_ctx = getattr(context, "tool_context", None)
    was_prov, has_pending = bool(getattr(account, "unsettled_provisional", False)), bool(getattr(context, "_pending_carried_excluded_pins", None))
    has_unsettled = bool((getattr(context, "_unsettled_wait_exits", None) or {})
                         or (tool_ctx is not None and (getattr(tool_ctx, "_unsettled_wait_exits", None) or {})))
    if not (was_prov or has_pending or has_unsettled):
        return account
    if has_pending and tool_ctx is not None:
        _carried_table(tool_ctx)
    busy = _reconcile_staged_unsettled(tool_ctx, waiter=context)
    acting = is_acting_round_call(role, round_wake=round_wake)
    from ouroboros.model_slots import kept_route_binding
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.route_choice import ROUTE_MOVED_WAKE, live_route_scope
    if tool_ctx is not None and (acting or was_prov):
        carried = carried_excluded_pin(tool_ctx, role, route)
        if carried is not None and not pin_is_excluded(role, route, carried) and exclusion_stands(carried, role):
            if account is None or was_prov or getattr(carried, "ignored_slot", ()) != getattr(account, "ignored_slot", ()):
                return carried
        if role_ig := carried_ignored_slot(tool_ctx, role):
            with live_route_scope():
                live = kept_route_binding(*route, role)
            if live and slot_is_excluded(role, live, role_ig) and (account is None or was_prov or str(account) == str(live[2])):
                raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
    if (b_item := busy.get(_carried_key(role, helper=not acting)) or (busy.get(role) if (was_prov or getattr(account, "ignored_slot", ())) else None)) is not None:
        raw = b_item.get("route") or ("", False)
        item_route = (str(raw[0] or ""), bool(raw[1]))
        if _same_route_dest(item_route, route):
            acct = str(b_item.get("account_intent") or "")
            return settings_pin(acct, (*item_route, acct), restore_none=bool(b_item.get("restore_none", False)), unsettled_provisional=True)
        raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
    if was_prov:
        with live_route_scope():
            live = kept_route_binding(*route, role)
        if not live or str(live[2]) != str(account):
            raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
        return settings_pin(live[2], live, restore_none=True) if getattr(account, "restore_none", False) else str(live[2])
    return account


def watch_guard_slot(waiter: Any, wait_id: str, role: str, ignored_slot: tuple) -> tuple[tuple, bool]:
    """Guard Main rollback markers and non-Main armed receipt-rollback rows without bypassing unconfirmed-mail discovery."""
    from ouroboros.llm_route_options import _main_save_slot_from_row, _read_canonical_row

    row, busy = _read_canonical_row(waiter, wait_id)
    if busy:
        return (), True
    extra = ()
    if row and waiter._owns_wait(row) and row.get("state") == "waiting":
        if role == "main":
            extra = _main_save_slot_from_row(row)
        owed = row.get("pending_action")
        if _switch_may_be_saved(row, owed) and row.get("saved_request_id") != owed.get("request_id"):
            extra = merge_exclusions(extra, _switch_slot_from_row(role, row, owed))
    return merge_exclusions(extra, ignored_slot), False


def resolve_wait_exit(waiter: Any, wait_id: str, row: dict, role: str, from_settings: bool, kwargs: dict,
                      account_intent: str, ignored_slot: tuple, resolution: str, *, round_wake: bool) -> Any:
    """Atomically capture canonical unapplied exclusions inside the resolving mutation; on persistent ``StoreBusy``,
    preserve the caller's control interruption, release local quota custody, owe canonical settlement + monotonic
    supervisor event publication, and stage unsettled wait identity so cold resume reconciles exclusions."""
    import time
    from ouroboros import custody_owed, llm_route_options
    from ouroboros.store import StoreBusy
    from ouroboros.utils import utc_now_iso

    local_excluded = (llm_route_options.reconcile_exclusion(role, row, ignored_slot)
                      if from_settings and resolution != "model_switched" else ())
    row.pop("_resolved_prior", None)
    res, settled = None, False
    for attempt in range(5):
        try:
            res, settled = waiter._publish(row, resolution=resolution), True
            break
        except StoreBusy:
            if attempt < 4: time.sleep(0.01)
    if not settled:
        if from_settings and resolution != "model_switched":
            eff, busy = llm_route_options._effective_ignored_slot(waiter, wait_id, role, local_excluded)
            if excluded := (local_excluded if busy else merge_exclusions(eff, local_excluded)):
                llm_route_options.carry_wait_exclusion(waiter, role, True, kwargs, account_intent, excluded, round_wake=round_wake)
        waiter.quota_leave(wait_id, str(row.get("_slot_id") or ""))
        resolved_at, stopped_clock = utc_now_iso(), {**waiter.quota_clock_snapshot(), "active": False}
        prev = kwargs.get("model_account_override")
        root_str, task_id = str(getattr(waiter, "canonical_root", "") or getattr(waiter, "drive_root", "") or ""), str(getattr(waiter, "task_id", "") or "")
        unsettled_meta = {
            "wait_id": wait_id, "role": role, "route": [str(kwargs.get("model") or ""), bool(kwargs.get("use_local"))],
            "account_intent": str(account_intent or ""), "from_settings": bool(from_settings and resolution != "model_switched"),
            "restore_none": bool(prev is None or getattr(prev, "restore_none", False)),
            "resolution": resolution, "updated_at": resolved_at, "round_wake": bool(round_wake), "drive_root": root_str, "task_id": task_id,
        }
        with waiter.lock:
            row["state"], row["resolution"], row["updated_at"] = "resolved", resolution, resolved_at
            unsettled = getattr(waiter, "_unsettled_wait_exits", None)
            if not isinstance(unsettled, dict):
                unsettled = waiter._unsettled_wait_exits = {}
            unsettled[wait_id], min_rev = unsettled_meta, int(waiter.revision)
        mutate_row, owns_wait, event_queue, waiter_ref = waiter.mutate_row, waiter._owns_wait, getattr(waiter, "event_queue", None), weakref.ref(waiter)

        def _settle_canonical() -> None:
            captured: list[tuple[dict, tuple]] = []

            def _mark_resolved(previous):
                prior = previous or {}
                if not prior or not owns_wait(prior) or prior.get("state") != "waiting": return None
                late_ex = _row_unapplied_exclusion(role, prior) if from_settings and resolution != "model_switched" else ()
                captured.append((copy.deepcopy(prior), late_ex))
                live_w = waiter_ref()
                rev_base = max(min_rev, int(prior.get("revision") or 0), int(getattr(live_w, "revision", 0) or 0) if live_w is not None else 0)
                value = {**prior, "state": "resolved", "resolution": resolution, "requires_owner_action": False,
                         "updated_at": resolved_at, "revision": rev_base + 1, **({"_unapplied_exclusion": _serialize_slot_list(late_ex)} if late_ex else {})}
                value.pop("pending_action", None); value.pop("_mail_write_unconfirmed", None)
                return value

            stored, live_waiter = mutate_row(wait_id, _mark_resolved), waiter_ref()
            if live_waiter is not None:
                with live_waiter.lock:
                    if isinstance(stored, Mapping) and int(stored.get("revision") or 0) > live_waiter.revision: live_waiter.revision = int(stored["revision"])
                    if isinstance(stored, Mapping) and wait_id in getattr(live_waiter, "waits", {}): live_waiter.waits[wait_id].update(stored)
                    (getattr(live_waiter, "_unsettled_wait_exits", None) or {}).pop(wait_id, None)
                    clock = live_waiter.quota_clock_snapshot()
                    clock["revision"] = max(int(clock.get("revision") or 0), int((stored or {}).get("revision") or 0))
                if captured and captured[-1][1]:
                    llm_route_options.carry_wait_exclusion(live_waiter, role, True, kwargs, account_intent, captured[-1][1], round_wake=round_wake)
            else:
                clock = {**stopped_clock, "revision": max(int(stopped_clock.get("revision") or 0), int((stored or {}).get("revision") or 0)), "observed_at": time.time(), "active": False}
            if captured and isinstance(stored, Mapping):
                event = {"type": "task_model_wait", "ts": utc_now_iso(), "task_id": task_id,
                         **{k: copy.deepcopy(v) for k, v in stored.items() if not k.startswith("_")}, "quota_clock": clock, "is_progress": False}
                if event_queue is not None: event_queue.put(event)
                elif root_str:
                    from ouroboros import dialogue_store
                    dialogue_store.append_quietly(pathlib.Path(root_str), "progress", event)

        custody_owed.owe(("model_wait_exit", root_str, task_id, wait_id), _settle_canonical, label=f"model_wait_exit:{wait_id}")
        return None
    prior = row.pop("_resolved_prior", None)
    if from_settings and resolution != "model_switched":
        canonical = prior if isinstance(prior, Mapping) else (res if isinstance(res, Mapping) else None)
        if canonical is not None: excluded = merge_exclusions(_row_unapplied_exclusion(role, canonical), local_excluded)
        else:
            eff, busy = llm_route_options._effective_ignored_slot(waiter, wait_id, role, local_excluded)
            excluded = local_excluded if busy else merge_exclusions(eff, local_excluded)
        if excluded: llm_route_options.carry_wait_exclusion(waiter, role, True, kwargs, account_intent, excluded, round_wake=round_wake)
    return res


def check_active_forced_retry_after(role: str, model: str, use_local: bool, pin: Any, *, account: Any = None) -> None:
    """Enforce active same-round Retry-After deadlines on every nested/repaired forced dispatch."""
    forced_ctx = active_forced_context()
    if forced_ctx is None:
        return
    pin_str = str(pin or "")
    carry_src = account if getattr(account, "ignored_slot", ()) else pin
    check_pin = (settings_pin(pin_str, (str(model or ""), bool(use_local), pin_str),
                              restore_none=bool(getattr(carry_src, "restore_none", False)),
                              ignored_slot=getattr(carry_src, "ignored_slot", ()))
                 if getattr(carry_src, "ignored_slot", ()) else pin_str)
    forced_acting_account(forced_ctx, model, bool(use_local), role, check_pin)


def reconcile_ultrafast_processing(target: dict, parameters: dict, account: dict, work: Any) -> Any:
    """Drop stale route-bound ``ultrafast`` preference when actual dispatch route/account differs from its carrier."""
    processing = parameters.get("_processing_submission", target.get("processing_preference"))
    if processing == "ultrafast" and work is not None:
        from ouroboros.model_slots import task_processing_preference
        from ouroboros.route_choice import PROCESSING_KEY, processing_snapshot
        carrier = processing_snapshot((getattr(work, "task_metadata", None) or {}).get(PROCESSING_KEY))
        actual_pin = str(account.get("profileId") or "") if account.get("mode") == "pin" else ""
        if carrier and "route" in carrier and list(carrier["route"]) != [target["usage_model"], False, actual_pin]:
            processing = target["processing_preference"] = task_processing_preference(
                {"task_metadata": work.task_metadata}, model_role=parameters.get("model_role", ""))
    return processing


def forced_acting_account(ctx: Any, model: str, use_local: bool, role: str, account: Optional[str]) -> Optional[str]:
    """Enforce active same-round Retry-After deadlines before every forced dispatch attempt, including movement retries."""
    owner_ctx, usage, round_idx = getattr(getattr(ctx, "tools", None), "_ctx", None), getattr(ctx, "accumulated_usage", None), getattr(ctx, "round_idx", None)
    if not isinstance(usage, dict) or round_idx is None or getattr(owner_ctx, "_late_report_ref", ""): return account
    from ouroboros.failure_classification import RecoveryRoutes, _continuation_binding, retry_after_remaining
    from ouroboros.transport_custody import round_call_tail
    if not any(map(retry_after_remaining, round_call_tail(usage, round_idx))): return account
    from ouroboros.model_slots import kept_route_binding
    from ouroboros.model_wait import ModelWaitInterrupted, current_model_wait
    from ouroboros.route_choice import live_route_scope
    recovery, waiter = RecoveryRoutes(usage, round_idx), getattr(owner_ctx, "model_wait_context", None) or current_model_wait()
    overrides, route = (waiter.overrides if waiter is not None else None), (str(model or ""), bool(use_local))
    with live_route_scope():
        eff_over = {**(overrides or {}), role: {"model_account_override": account}} if account is not None else overrides
        binding = kept_route_binding(*route, role, overrides=eff_over)
        if binding and recovery.holds(binding)[0]:
            carry_held_exclusion(owner_ctx, role, binding, account)
            raise ModelWaitInterrupted("forced_retry_after_held", role=role)
        if not binding and account is None and _continuation_binding(*route, "") is not None and recovery.has_route_hold(route):
            raise ModelWaitInterrupted("forced_retry_after_held", role=role)
        if account is None and binding and _continuation_binding(*route, binding[2]) is not None:
            return settings_pin(binding[2], (*route, binding[2]))
    return account


def task_binding_or_fallback(task: dict, *, context_fit_plan: Any, overrides: dict | None,
                             send_route: tuple[str, bool], fallback: Any) -> tuple[Any, bool]:
    """Resolve ``task_model_binding``; return ``(fallback, False)`` on ``ConnectionUnavailable``."""
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.model_slots import task_model_binding
    try: return task_model_binding(task, context_fit_plan=context_fit_plan, overrides=overrides, send_route=send_route)[1], True
    except ConnectionUnavailable: return fallback, False


def forced_acting_account_fn(ctx: Any): return functools.partial(forced_acting_account, ctx)


def serialize_carried_excluded_pins(ctx: Any) -> dict:
    """Serialize acting-round carried exclusion pins (and any still-unsettled StoreBusy wait identities) into JSON."""
    out: dict[str, Any] = {}
    for role, entry in _carried_table(ctx).items():
        if str(role).startswith("helper:") or not isinstance(entry, tuple) or len(entry) != 2: continue
        route, pin = entry
        if not exclusion_slots(getattr(pin, "ignored_slot", ())): continue
        binding = getattr(pin, "settings_binding", None)
        out[str(role)] = {"route": [str(route[0] or ""), bool(route[1])], "pin": str(pin or ""),
                          "settings_binding": [str(binding[0] or ""), bool(binding[1]), str(binding[2] or "")] if binding is not None else None,
                          "restore_none": bool(getattr(pin, "restore_none", False)), "ignored_slot": _serialize_slot_list(getattr(pin, "ignored_slot", ()))}
    waiter = getattr(ctx, "model_wait_context", None) if ctx is not None else None
    unsettled = [dict(v) for bucket in (getattr(waiter, "_unsettled_wait_exits", None), getattr(ctx, "_unsettled_wait_exits", None)) if isinstance(bucket, Mapping) for v in bucket.values() if isinstance(v, Mapping) and v.get("from_settings")]
    if unsettled: out["__unsettled_waits__"] = unsettled
    return out


def restore_carried_excluded_pins(ctx: Any, saved: Any) -> None:
    """Restore JSON-serialized acting-round carried exclusions and reconcile any unsettled StoreBusy wait identities."""
    if ctx is None or not isinstance(saved, Mapping): return
    for role, item in saved.items():
        if role == "__unsettled_waits__" and isinstance(item, list):
            bucket = getattr(ctx, "_unsettled_wait_exits", None)
            if not isinstance(bucket, dict): bucket = ctx._unsettled_wait_exits = {}
            for entry in item:
                if isinstance(entry, Mapping) and entry.get("wait_id"): bucket[str(entry["wait_id"])] = dict(entry)
            _reconcile_staged_unsettled(ctx); continue
        if not isinstance(role, str) or not role or role.startswith("helper:") or not isinstance(item, Mapping): continue
        raw_route = item.get("route")
        if not isinstance(raw_route, (list, tuple)) or len(raw_route) < 2: continue
        route, raw_binding = (str(raw_route[0] or ""), bool(raw_route[1])), item.get("settings_binding")
        binding = ((str(raw_binding[0] or ""), bool(raw_binding[1]), str(raw_binding[2] or "")) if isinstance(raw_binding, (list, tuple)) and len(raw_binding) == 3 else None)
        if not (ignored := _deserialize_slot_list(item.get("ignored_slot"))): continue
        carry_excluded_pin(ctx, role, route, settings_pin(str(item.get("pin") or ""), binding, verified_retry=True, restore_none=bool(item.get("restore_none", False)), ignored_slot=ignored, unresolved_hold=False), acting=True)


def serialize_waiter_exclusions(waiter: Any) -> dict:
    """Serialize carried exclusions from ``waiter.tool_context`` or staged pending/unsettled exits if unbound."""
    if waiter is None: return {}
    if (ctx := getattr(waiter, "tool_context", None)) is not None: return serialize_carried_excluded_pins(ctx)
    out = dict(p) if isinstance(p := getattr(waiter, "_pending_carried_excluded_pins", None), Mapping) and p else {}
    unsettled = [dict(v) for v in (getattr(waiter, "_unsettled_wait_exits", None) or {}).values() if isinstance(v, Mapping) and v.get("from_settings")]
    if unsettled: out["__unsettled_waits__"] = unsettled
    return out


def restore_waiter_exclusions(waiter: Any, saved: Any) -> None:
    """Restore carried exclusions onto ``waiter.tool_context`` now, or stage them until ``tool_context`` binds."""
    if not isinstance(saved, Mapping) or not saved: return
    if (ctx := getattr(waiter, "tool_context", None)) is not None: restore_carried_excluded_pins(ctx, saved)
    elif waiter is not None: waiter._pending_carried_excluded_pins = dict(saved)


def isolate_preview_exclusions(preview: Any, ctx: Any, state: Mapping) -> None:
    """Give a cold-route ``preview`` an independent exclusion table so preview reads never mutate live ``ctx``."""
    live_table, live_unsettled, waiter = getattr(ctx, "_carried_excluded_pins", None), getattr(ctx, "_unsettled_wait_exits", None), getattr(ctx, "model_wait_context", None)
    preview._carried_excluded_pins = dict(live_table) if isinstance(live_table, dict) else {}
    w_unsettled = getattr(waiter, "_unsettled_wait_exits", None) if waiter is not None else None
    preview._unsettled_wait_exits = {**(dict(w_unsettled) if isinstance(w_unsettled, dict) else {}), **(dict(live_unsettled) if isinstance(live_unsettled, dict) else {})}
    if waiter is not None and callable(getattr(waiter, "read_rows", None)) and hasattr(preview, "model_wait_context"):
        preview.model_wait_context.read_rows = waiter.read_rows
    if isinstance(pending := (getattr(waiter, "_pending_carried_excluded_pins", None) if waiter is not None else None), Mapping) and pending:
        restore_carried_excluded_pins(preview, pending)
    restore_route_exclusions(preview, state)


def restore_route_exclusions(ctx: Any, state: Mapping) -> None:
    """Restore same-task carried exclusions from a continuation state before route fitting or dispatch."""
    if ctx is None or not isinstance(state, Mapping): return
    saved_task, cur_task = str(state.get("task_id") or ""), str(getattr(ctx, "task_id", "") or "")
    if saved_task and cur_task and saved_task != cur_task: return
    if raw := (state.get("carried_excluded_pins") or (state.get("model_wait") or {}).get("carried_excluded_pins")):
        restore_carried_excluded_pins(ctx, raw)
