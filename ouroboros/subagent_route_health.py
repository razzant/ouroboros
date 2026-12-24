"""Route capability admission and engine-owned scoped quota observations.

The same reader serves dispatch and direct starts. Quota unknowns never refuse
admission; only the engine's start verdict proves that an attempt can run. A
model selector the engine resolves (a family, a context offer) is the exception
that fails closed: unread is refused.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping, Optional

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
    pinned_profile: str = "", request: Any = None, capabilities: Optional[Mapping[str, Any]] = None,
    for_dispatch: bool = False, ctx: Any = None,
) -> tuple[str, str]:
    """Check the requested access/marker shape, not aggregate doctor health.

    Doctor status concerns the default store, not the credential pool. An
    unpinned harness's explicit owner-disabled toggle still refuses; a strict
    profile pin keeps its historical exception. Execution-delegated marker
    support is an engine-version wire floor, not proof of OS containment.
    Engine quota blocks supply dated resets to existing caller guards; unknowns
    stay fail-open. A positive observation never guarantees a later start.
    A ``family/<key>`` or ``context/<window>/<model>`` model needs the serving
    engine's declaration (``family_admission``; ``request``, a recorded body a
    retry would replay) before its quota is read with that model.
    ``capabilities`` is a read from the same gateway for this admission, never a retained snapshot.
    """
    from ouroboros.config import CLAUDEXOR_DELEGATED_MARKER_MIN_VERSION
    from ouroboros.gateways.claudexor import engine_at_least
    from ouroboros.route_spec import is_model_context_selector

    context = is_model_context_selector(route_id, route_model)
    catalog = capabilities
    if catalog is None:
        catalog = context_run_capabilities(gateway) if context else gateway.agent_capabilities()
    if context and (reason := family_admission(gateway, route_model, request, harness=route_id, capabilities=catalog)):
        return reason, ""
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
    if not context and (family := family_admission(gateway, route_model, request, harness=route_id, capabilities=catalog)):
        return family, ""
    window, reset_at = _subscription_window(gateway, route_id, route_model, pinned_profile, pure_quota=for_dispatch)
    if for_dispatch and window == "exhausted" and reset_at:
        from ouroboros.claudexor_credit_dispatch import approval_for_send

        # At least one login's whole quota is spent and a live consent covers
        # the route. The engine still admits the paid start, or refuses typed.
        if approval_for_send(gateway, route_id, route_model, pinned_profile, ctx=ctx, require_eligible=True) is not None:
            return "", ""
    return "", reset_at


def context_run_capabilities(gateway: Any) -> dict:
    """Read once: an empty object cannot prove the model strict, and must not trigger a second read."""
    try:
        catalog = gateway.agent_capabilities()
    except Exception:  # noqa: BLE001 - unread capabilities keep a window unsent
        return {}
    return catalog if isinstance(catalog, dict) else {}


def family_admission(gateway: Any, model: str, request: Any = None, *, harness: Any = None,
                     capabilities: Any = None) -> str:
    """'' unless ``model`` is a model selector this engine cannot be shown to run.

    Only the engine resolves a family; an engine whose serving catalog does not
    declare families would take the selector for a native model id, so the
    selector is refused typed before anything is sent. The declaration is read
    from the ONE harness-models operation (``claudexor_metadata.model_families_declaration``):
    a catalog that was not read, or whose models operation is duplicated or
    malformed, says nothing either way and is refused as unread, not as
    unsupported. A native model reads nothing here and is never restricted.

    A context offer (``route_spec.is_model_context_selector``, on the ``harness``
    a caller names or else on those its ``request`` names; never on a fallback's)
    is read the same way from ``model_contexts_declaration`` and needs ``strictModel`` among
    the engine's ``runControlKeys`` (``capabilities``, when the caller has read
    them): it runs as chosen or not at all. A ``request`` given (the body a
    resend or a reconciling POST would send) must already carry ``strictModel:
    true``; the body a new start builds adds it (``tools/delegate._start_request``,
    ``review_session_preparation``). Accepted work is looked up before this gate.
    """
    from ouroboros.gateways.claudexor_metadata import model_contexts_declaration, model_families_declaration
    from ouroboros.route_spec import is_model_context_selector, is_model_family_selector

    body = request if isinstance(request, dict) else {}
    pool = body.get("harnesses") if isinstance(body.get("harnesses"), list) else []
    named = [harness] if harness is not None else [body.get("primaryHarness"), *pool]
    context = any(is_model_context_selector(name, model) for name in named)
    if not context and not is_model_family_selector(model):
        return ""
    if context and isinstance(request, dict) and request.get("strictModel") is not True:
        return "model_context_not_strict"
    try:
        operations = gateway.operations()
    except Exception:  # noqa: BLE001 - no catalog read is no declaration: fail closed, never send
        operations = []
    kind = "model_context" if context else "model_family"
    declared = (model_contexts_declaration if context else model_families_declaration)(operations)
    if declared != "declared":
        return f"{kind}_unsupported" if declared == "undeclared" else f"{kind}_capability_unread"
    if not context:
        return ""
    catalog = context_run_capabilities(gateway) if capabilities is None else capabilities
    keys = catalog.get("runControlKeys") if isinstance(catalog, dict) else None
    if not isinstance(keys, list) or not all(isinstance(key, str) and key for key in keys):
        return "model_context_capability_unread"  # a malformed list proves neither support nor its absence
    return "" if "strictModel" in keys else "model_context_unsupported"


_ROUTE_BLOCKED = ("This delegated route cannot run now, and this call sent nothing. The reason stands beside these words, and "
                  "reset_at says when the route opens again where that is known. An API model in its place would spend "
                  "metered money: a choice to make, never an automatic fallback.")
_FAMILY_REFUSED = {
    "model_family_unsupported": "This engine does not resolve model families, so the row's family/<key> model was "
                                "NOT sent (it would run as an unknown native id). Update the engine, or pick an exact "
                                "model of that route in Settings › Agents.",
    "model_family_capability_unread": "The engine's operation catalog could not be read, so whether it resolves the "
                                      "row's family/<key> model is unknown; nothing was sent. Retry once the engine "
                                      "answers, or pick an exact model of that route in Settings › Agents.",
    "model_context_unsupported": "This engine cannot run the row's chosen context window as chosen (it does not list "
                                 "context offers or cannot keep the model strict), so nothing was sent. Update "
                                 "Claudexor, or choose Default under Context in Settings › Agents.",
    "model_context_capability_unread": "The engine's operation catalog or run controls could not be read, so whether "
                                       "it can run the row's chosen context window is unknown; nothing was sent. Retry "
                                       "once the engine answers, or choose Default under Context in Settings › Agents.",
    "model_context_not_strict": "This recorded start names a context window without strictModel, so the engine could "
                                "run it as another model; it was not sent again. Look up and resolve the original "
                                "invocation before starting another run.",
}


def family_refusal_detail(reason: str) -> str:
    """A ``family_admission`` refusal's cause and next step in words; '' for any other code."""
    return _FAMILY_REFUSED.get(reason, "")


def route_refusal_detail(reason: str) -> str:
    """The words of a blocked delegated start: a family refusal names its own cause and next step."""
    return family_refusal_detail(reason) or _ROUTE_BLOCKED


def check_start_route(ctx: Any, gateway: Any, route: Any, authority: Any, retry_token: str, beside: Any,
                      *, actor: Mapping[str, Any], request: Any) -> tuple[Any, Optional[Mapping[str, Any]]]:
    """Return the refusal or the serving catalog admitted for this single ``delegate_start``.

    A retry keeps its invocation, authority and recorded preparation (``beside``); only a physical replay checks
    the current route. No catalog is retained between starts.
    """
    from ouroboros.delegate_evidence import record_start_blocked
    from ouroboros.delegate_shared import _fail
    from ouroboros.delegate_start_claims import PENDING_START_RETRY
    from ouroboros.helper_receipt import service_gap_fact
    from ouroboros.persistent_reasoning import start_gate
    from ouroboros.route_spec import is_model_context_selector
    from ouroboros.subagents import resolve_subagent_executor, route_health  # the surface every start and test binds
    from ouroboros.subscription_census import note_limit_failure

    refusal, catalog = start_gate(ctx, gateway, actor, route, authority, request=request, retry_of=retry_token, beside=beside)
    if refusal is not None:
        return refusal, None
    if catalog is None:
        catalog = (context_run_capabilities(gateway) if is_model_context_selector(route.route_id, route.model)
                   else gateway.agent_capabilities())
    unavailable, reset_at = route_health(gateway, route.route_id, authority, route_model=route.model,
                                         pinned_profile=route.profile_id, request=request, capabilities=catalog,
                                         for_dispatch=not retry_token, ctx=ctx)
    resolution = resolve_subagent_executor("harness", route=route, unavailable_reason=unavailable, reset_at=reset_at)
    if not resolution.blocked:
        return None, catalog
    record_start_blocked(ctx, str(getattr(ctx, "task_id", "") or ""), resolution.reason)
    note_limit_failure(resolution.reason)
    detail = route_refusal_detail(resolution.reason)
    if retry_token and family_refusal_detail(resolution.reason):  # this call sent nothing; the first may have
        detail += " The original start stays pending and its outcome unknown; retry_of can look it up again."
    return _fail("delegate_start", resolution.reason, detail,
                 executor="blocked", reset_at=resolution.reset_at, route=route.route_id,
                 **({"pending_invocation_id": retry_token, "retry_hint": PENDING_START_RETRY, **service_gap_fact(beside)}
                    if retry_token else {"definitely_unrun": True})), None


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
