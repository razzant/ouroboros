"""Route capability admission and engine-owned scoped quota observations.

The same reader serves dispatch and direct starts. Quota unknowns never refuse
admission; only the engine's start verdict proves that an attempt can run. A
model family selector is the exception that fails closed: unread is refused.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ouroboros.subagents import DelegatedRunShape

# The thread answer/implement contract verified against the serving engine.
PLAN_THREAD_MIN_VERSION = "4.5.0"


def plan_capability(gateway: Any, catalog: dict, entry: dict, *, promotion: bool = False) -> str:
    """A plan needs the advertised mode and the versioned thread-turn contract."""
    from ouroboros.gateways.claudexor import engine_at_least

    supported = (engine_at_least(str(getattr(gateway, "engine_version", "") or ""), PLAN_THREAD_MIN_VERSION)
                 and "plan" in catalog.get("modes", [])
                 and ("modes" not in entry or "plan" in entry["modes"]))
    return "" if supported else ("same_session_promotion_unsupported" if promotion else "plan_thread_unsupported")


def route_health(
    gateway: Any, route_id: str, shape: DelegatedRunShape, *, route_model: str = "",
    pinned_profile: str = "", for_dispatch: bool = False, ctx: Any = None,
) -> tuple[str, str]:
    """Check the requested access/marker shape, not aggregate doctor health.

    Doctor status concerns the default store, not the credential pool. An
    unpinned harness's explicit owner-disabled toggle still refuses; a strict
    profile pin keeps its historical exception. Execution-delegated marker
    support is an engine-version wire floor, not proof of OS containment.
    Engine quota blocks supply dated resets to existing caller guards; unknowns
    stay fail-open. A positive observation never guarantees a later start.
    A ``family/<key>`` model needs the serving engine's declaration
    (``family_admission``) before its quota is read with that model.
    """
    from ouroboros.config import CLAUDEXOR_DELEGATED_MARKER_MIN_VERSION
    from ouroboros.gateways.claudexor import engine_at_least

    catalog = gateway.agent_capabilities()
    entry = next((row for row in catalog.get("harnesses") or []
                  if isinstance(row, dict) and str(row.get("id") or "") == route_id), None)
    if entry is None:
        return "route_not_in_capability_catalog", ""
    if not pinned_profile and entry.get("enabled") is False:
        return "route_disabled", ""
    if shape.mode == "plan" and (reason := plan_capability(gateway, catalog, entry)):
        return reason, ""
    supported = [str(v) for v in entry.get("accessProfilesSupported") or []]
    # Old engines translate delegated workspace_write to their confined full
    # adapter profile. Full itself must be advertised literally.
    if shape.access not in supported and not (
        shape.access == "workspace_write" and shape.delegated and "external_sandbox_full" in supported
    ):
        return f"access_profile_unsupported:{shape.access}", ""
    if shape.delegated and not engine_at_least(
        str(getattr(gateway, "engine_version", "") or ""), CLAUDEXOR_DELEGATED_MARKER_MIN_VERSION,
    ):
        return "engine_rejects_delegated_marker", ""
    if family := family_admission(gateway, route_model):
        return family, ""
    window, reset_at = _subscription_window(gateway, route_id, route_model, pinned_profile, pure_quota=for_dispatch)
    if for_dispatch and window == "exhausted" and reset_at:
        from ouroboros.claudexor_credit_dispatch import approval_for_send

        # At least one login's whole quota is spent and a live consent covers
        # the route. The engine still admits the paid start, or refuses typed.
        if approval_for_send(gateway, route_id, route_model, pinned_profile, ctx=ctx, require_eligible=True) is not None:
            return "", ""
    return "", reset_at


def family_admission(gateway: Any, model: str) -> str:
    """'' unless ``model`` is a model family selector this engine cannot be shown to run.

    Only the engine resolves a family; an engine whose serving catalog does not
    declare families would take the selector for a native model id, so the
    selector is refused typed before anything is sent. The declaration is read
    from the ONE harness-models operation (``claudexor_metadata.model_families_declaration``):
    a catalog that was not read, or whose models operation is duplicated or
    malformed, says nothing either way and is refused as unread, not as
    unsupported. A native model reads nothing here and is never restricted.
    """
    from ouroboros.gateways.claudexor_metadata import model_families_declaration
    from ouroboros.route_spec import is_model_family_selector

    if not is_model_family_selector(model):
        return ""
    try:
        operations = gateway.operations()
    except Exception:  # noqa: BLE001 - no catalog read is no declaration: fail closed, never send
        operations = []
    return {"declared": "", "undeclared": "model_family_unsupported"}.get(
        model_families_declaration(operations), "model_family_capability_unread")


_ROUTE_BLOCKED = ("The delegated route cannot run now. This is a typed blocker: do NOT silently fall back onto "
                  "metered API spend — decide explicitly (wait for the reset, deliver partial work, or ask the parent).")
_FAMILY_REFUSED = {
    "model_family_unsupported": "This engine does not resolve model families, so the row's family/<key> model was "
                                "NOT sent (it would run as an unknown native id). Update the engine, or pick an exact "
                                "model of that route in Settings › Agents.",
    "model_family_capability_unread": "The engine's operation catalog could not be read, so whether it resolves the "
                                      "row's family/<key> model is unknown; nothing was sent. Retry once the engine "
                                      "answers, or pick an exact model of that route in Settings › Agents.",
}


def family_refusal_detail(reason: str) -> str:
    """A ``family_admission`` refusal's cause and next step in words; '' for any other code."""
    return _FAMILY_REFUSED.get(reason, "")


def route_refusal_detail(reason: str) -> str:
    """The words of a blocked delegated start: a family refusal names its own cause and next step."""
    return family_refusal_detail(reason) or _ROUTE_BLOCKED


def _exhausted_window(gateway: Any, route_id: str, route_model: str = "",
                      pinned_profile: str = "") -> tuple[bool, str]:
    state, reset_at = _subscription_window(gateway, route_id, route_model, pinned_profile)
    return state in ("exhausted", "cooldown"), reset_at


def _subscription_window(gateway: Any, route_id: str, route_model: str, pinned_profile: str,
                         *, pure_quota: bool = False) -> tuple[str, str]:
    """Read exact engine scope; no host aliases, prefix table or monetary admission.

    A legacy/unhonored selector supplies observations, not exact availability.
    A stale/missing subject without a live dated block stays unknown and fail-open;
    a healthy sibling cannot rescue a strict pin. Unsupported gateways prove nothing.
    """
    from ouroboros.claudexor_observations import quota_availability, read_quota
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    if not callable(getattr(gateway, "quota_state", None)):
        return "unknown", ""
    try:
        value = read_quota(gateway, model=route_model or None)
    except ClaudexorUnavailable:
        return "unknown", ""
    verdict = quota_availability(value, route_id, model=route_model or None, profile=pinned_profile, pure_quota=pure_quota)
    return verdict["state"], verdict.get("resets_at") or ""
