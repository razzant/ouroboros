"""Control-plane handler for ``switch_model`` and ``schedule_subagent`` serving ``route_options``.

Owner decisions 2026-12-05 (1A, 2B, 3A, 4A):
- Zero new control verbs: extends ``switch_model`` and ``schedule_subagent``.
- ``route_scope="work"`` sets or clears (``{}``) work-local OpenRouter serving options for
  the caller's next rounds without disturbing ``route_choice.following(role)``.
- ``route_scope="standing"`` saves or clears ``state/serving_preferences.json`` for any
  exact OpenRouter ``(connection, model)`` route (including another route via ``route=…``,
  so a focus on Codex/Anthropic can tune its subagents' OpenRouter model without switching
  itself). Restricted to integrating foci (Main, Project-room roots, and Background
  Consciousness at Full autonomy only); children/subagents/reviewers/nannies are refused.
- Verified ``owner_words`` entries carry ``by="owner_words"`` and reach running work on
  its next eligible call.
- Mandatory R3 reply-ceiling guard: outside Cyber Pro (without ``owner_words``), refuses
  any preference that would shrink the active route's proven reply ceiling below its
  lawful baseline.
"""

from __future__ import annotations

import copy
import json
from typing import Any, Dict, Mapping, Optional, Tuple

from ouroboros.openrouter_routing import (
    RouteOptionsError,
    admitted_endpoints,
    catalog_quantization_summary,
    compose_openrouter_routing,
    validate_openrouter_route_options,
)
from ouroboros.provider_models import parse_model_route
from ouroboros.serving_preferences import (
    canonical_route_key,
    clear_serving_preference,
    resolve_standing_layers,
    save_serving_preference,
)
from ouroboros.tool_access_paths import canonical_data_root


def _consciousness_autonomy_is_full(ctx: Any) -> bool:
    """Consciousness wakes may write standing preferences only at Full autonomy (matching consciousness_authority)."""
    from ouroboros.consciousness_authority import LEVEL_FULL, is_consciousness_origin, normalize_level
    from ouroboros.runtime_limits import get_consciousness_autonomy

    meta = getattr(ctx, "task_metadata", None)
    if not isinstance(meta, Mapping):
        return True
    is_consciousness = (
        is_consciousness_origin(meta)
        or str(meta.get("model_role") or "").strip().lower() == "consciousness"
        or str(getattr(ctx, "current_task_type", "") or meta.get("type") or "").strip().lower() == "consciousness"
    )
    if not is_consciousness:
        return True
    raw_level = (
        meta.get("consciousness_autonomy")
        or meta.get("consciousness_autonomy_level")
        or meta.get("autonomy_level")
        or meta.get("consciousness_level")
        or ""
    )
    if str(raw_level).strip():
        return normalize_level(raw_level) == LEVEL_FULL
    return normalize_level(get_consciousness_autonomy()) == LEVEL_FULL


def _active_reply_ceiling_check(
    route_model: str,
    target: Mapping[str, Any],
    *,
    baseline_routing: Mapping[str, Any],
    proposed_routing: Mapping[str, Any],
    drive_root: Any,
    is_main_focus: bool,
) -> Optional[str]:
    """Mandatory R3 guard: verify proposed routing does not shrink active Main reply ceiling below baseline."""
    if not is_main_focus:
        return None
    from ouroboros.context_budget import MAIN_REPLY_RESERVE_TOKENS, main_reply_ceiling
    from ouroboros.response_limits import resolve_response_limit

    cap = target.get("capability_route") if isinstance(target.get("capability_route"), Mapping) else {}
    limit = resolve_response_limit(
        drive_root,
        provider="openrouter",
        model=str(cap.get("model") or route_model),
        base_url=str(cap.get("base_url") or target.get("base_url") or ""),
        allow_fetch=False,
    )
    base_proven = limit.proven_output_tokens(dict(target), dict(baseline_routing))
    prop_proven = limit.proven_output_tokens(dict(target), dict(proposed_routing))
    base_ceil = main_reply_ceiling(MAIN_REPLY_RESERVE_TOKENS, base_proven, True)
    prop_ceil = main_reply_ceiling(MAIN_REPLY_RESERVE_TOKENS, prop_proven, True)
    if base_proven > 0 and prop_ceil < base_ceil:
        return (
            f"would_lower_reply_ceiling: proposed route_options would lower Main's proven reply ceiling "
            f"from {base_ceil:,} to {prop_ceil:,} tokens (baseline proven={base_proven:,}, "
            f"proposed proven={prop_proven:,}). Cite owner_words or adjust the provider pool."
        )
    return None


def _parse_route_options_arg(raw: Any) -> Dict[str, Any]:
    """Accept a JSON object (or defensively a JSON object string); ``{}`` clears caller's layer."""
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except ValueError as exc:
            raise RouteOptionsError("invalid_route_options", f"route_options JSON string could not be parsed: {exc}") from exc
        raw = parsed
    return validate_openrouter_route_options(raw)


def apply_switch_model_route_options(
    ctx: Any,
    *,
    route_options: Any,
    route_scope: str = "work",
    route: str = "",
    why: str = "",
    owner_words: str = "",
    target_model: str = "",
    target_local: bool = False,
    dry_run: bool = False,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Validate and apply ``route_options`` for ``switch_model``.

    Returns ``(receipt_dict, "")`` on success or ``(None, refusal_message)`` on failure.
    Validates everything before mutating context or standing storage; pass ``dry_run=True``
    for pre-flight validation ahead of a combined model/effort mutation.
    """
    from ouroboros.lead_fact import is_integrating_focus
    from ouroboros.llm_routing import _resolve_or_provider, resolve_target
    from ouroboros.owner_words import cited_owner_basis
    from ouroboros.pricing import read_openrouter_endpoint_catalog
    from ouroboros.tools.control_models import cyber_pro as is_cyber_pro

    scope_norm = str(route_scope or "work").strip().lower()
    if scope_norm not in ("work", "standing"):
        return None, "⚠️ invalid_route_scope: route_scope must be 'work' or 'standing'."
    if route and scope_norm != "standing":
        return None, "⚠️ invalid_route_scope: explicit 'route' target requires route_scope='standing'."

    try:
        validated = _parse_route_options_arg(route_options)
    except RouteOptionsError as exc:
        return None, f"⚠️ {exc.code}: {exc.message}"

    clearing = not validated
    effective_route = str(route or target_model or getattr(ctx, "active_model_override", None)
                          or getattr(ctx, "active_model", "") or "").strip()
    effective_local = False if route else bool(target_local)
    if not effective_route:
        return None, "⚠️ no_active_route: no model route is active or specified."

    parsed = parse_model_route(effective_route, use_local=effective_local)
    if effective_local or parsed.local or not parsed.valid or parsed.kind != "openrouter":
        lane = "local" if (effective_local or parsed.local) else (parsed.kind or "unknown")
        return None, f"⚠️ no_serving_choice_on_lane: route '{effective_route}' ({lane}) has no OpenRouter serving options."

    drive_root = canonical_data_root(ctx) if getattr(ctx, "drive_root", None) else None
    cyber = is_cyber_pro(ctx)
    canonical = canonical_route_key(effective_route)

    verified_owner = False
    if str(owner_words or "").strip():
        basis, err = cited_owner_basis(ctx, owner_words, call_speech=True)
        if err or not basis:
            return None, "⚠️ owner_words_unverified: cite your human's exact words to record an owner_words route preference."
        verified_owner = True

    if scope_norm == "standing":
        if not is_integrating_focus(ctx):
            return None, (
                "⚠️ children_cannot_set_standing: delegated children, reviewers, and nannies may only set "
                "route_scope='work'; ask your parent or an integrating focus to save a standing preference."
            )
        if not _consciousness_autonomy_is_full(ctx):
            return None, (
                "⚠️ consciousness_standing_requires_full: Background Consciousness may save standing "
                "route preferences only at Full autonomy (route_scope='work' works for this wake)."
            )

    try:
        target = resolve_target(effective_route)
    except Exception as exc:
        return None, f"⚠️ route_unavailable: could not resolve '{effective_route}': {exc}"

    owner_floor = _resolve_or_provider(target.get("provider_routing"))
    existing_owner_words, existing_standing = resolve_standing_layers(canonical, drive_root=drive_root)
    if scope_norm == "standing" and existing_owner_words and not verified_owner:
        return None, (
            f"⚠️ owner_words_protected: standing preference on '{canonical}' was set from owner_words; "
            "cite owner_words to replace or clear it, or let your human clear it in Costs -> Provider preferences."
        )
    catalog, observed_at = read_openrouter_endpoint_catalog(effective_route, allow_live_fetch=False)

    # Compose baseline vs proposed to verify floors, suffixes, quantization, and R3 output ceiling BEFORE mutating.
    try:
        baseline = compose_openrouter_routing(
            model=effective_route,
            owner_floor=owner_floor,
            owner_words_options=existing_owner_words,
            standing_options=None if scope_norm == "standing" else existing_standing,
            cyber_pro=cyber,
            catalog=catalog or None,
        )
        proposed_owner_words = (validated if (verified_owner and not clearing) else existing_owner_words)
        if verified_owner and clearing and scope_norm == "standing":
            proposed_owner_words = None
        proposed = compose_openrouter_routing(
            model=effective_route,
            owner_floor=owner_floor,
            owner_words_options=proposed_owner_words,
            standing_options=(None if (clearing or verified_owner) else validated) if scope_norm == "standing" else existing_standing,
            work_options=(None if scope_norm == "standing" else ({} if clearing else validated)),
            cyber_pro=cyber,
            catalog=catalog or None,
        )
    except RouteOptionsError as exc:
        return None, f"⚠️ {exc.code}: {exc.message}"

    if not cyber and not verified_owner and not clearing:
        is_main = is_integrating_focus(ctx) and (not route or canonical == canonical_route_key(
            str(target_model or getattr(ctx, "active_model", "") or "")
        ))
        r3_err = _active_reply_ceiling_check(
            effective_route,
            target,
            baseline_routing=baseline.provider,
            proposed_routing=proposed.provider,
            drive_root=drive_root,
            is_main_focus=is_main,
        )
        if r3_err:
            return None, f"⚠️ {r3_err}"

    if dry_run:
        return {"ok": True, "dry_run": True, "route": canonical, "effective_routing": proposed.provider}, ""

    # Apply mutation after full pre-flight validation succeeded.
    saved_record: Optional[Dict[str, Any]] = None
    if scope_norm == "standing":
        try:
            if clearing:
                saved_record = clear_serving_preference(canonical, drive_root=drive_root)
            else:
                saved_record = save_serving_preference(
                    canonical,
                    validated,
                    by="owner_words" if verified_owner else "mind",
                    why=why,
                    task_id=str(getattr(ctx, "task_id", "") or ""),
                    owner_words=owner_words if verified_owner else "",
                    drive_root=drive_root,
                )
        except RouteOptionsError as exc:
            return None, f"⚠️ {exc.code}: {exc.message}"
    else:
        # Work-scoped override: {} clears work override (returning to standing/owner floor); non-empty binds to route.
        setattr(ctx, "active_route_options", None if clearing else copy.deepcopy(validated))
        setattr(ctx, "active_route_options_route", "" if clearing else canonical)

    admitted = admitted_endpoints(catalog, proposed.provider) if catalog else None
    quant_summary = catalog_quantization_summary(catalog, admitted) if catalog else {"catalog_complete": False}

    receipt: Dict[str, Any] = {
        "ok": True,
        "scope": scope_norm,
        "action": "cleared" if clearing else "applied",
        "route": canonical,
        "by": "owner_words" if verified_owner else "mind",
        "effective_routing": proposed.provider,
        "provenance": proposed.provenance,
        "quantization": quant_summary,
        **({"catalog_observed_at": observed_at} if observed_at else {}),
        **({"standing": saved_record} if saved_record is not None else {}),
    }
    return receipt, ""


def format_route_options_receipt(receipt: Mapping[str, Any]) -> str:
    """Concise, machine-readable + human-readable receipt for ``switch_model(route_options=...)``."""
    return f"OK (route_options): {json.dumps(dict(receipt), ensure_ascii=False, sort_keys=True)}"


def switch_model_route_options_args_error(route_options: Any, route_scope: str, route: str) -> str:
    """Reject ``route`` or non-default ``route_scope`` when ``route_options`` is omitted."""
    if route_options is None and (str(route or "").strip() or str(route_scope or "work").strip().lower() != "work"):
        return "route and route_scope='standing' require route_options (pass {} to clear)."
    return ""


def preflight_route_options(ctx: Any, **kwargs: Any) -> str:
    """Pre-flight validate ``route_options`` before any model/effort mutation; returns refusal text without prefix or ``''``."""
    _receipt, err = apply_switch_model_route_options(ctx, dry_run=True, **kwargs)
    return err.removeprefix("⚠️ ") if err else ""


def commit_route_options(ctx: Any, **kwargs: Any) -> Tuple[str, str]:
    """Apply validated ``route_options``; returns ``(formatted_receipt, refusal_without_prefix)``."""
    receipt, err = apply_switch_model_route_options(ctx, dry_run=False, **kwargs)
    if err:
        return "", err.removeprefix("⚠️ ")
    return format_route_options_receipt(receipt or {}), ""


def run_cited_switch_with_route_options(ctx: Any, *, cited_switch: Any, refuse: Any, model: str, owner_words: str,
                                        scope: str, project_id: str, effort: str, model_as_typed: bool,
                                        ro_kw: Mapping[str, Any]) -> str:
    """Handle ``owner_words`` / non-work ``scope`` in ``switch_model`` with pre-flight ``route_options`` validation."""
    route_options = ro_kw.get("route_options")
    if route_options is not None and not (model or effort or scope != "work" or project_id):
        ro_note, ro_err = commit_route_options(ctx, owner_words=owner_words, **ro_kw)
        return refuse(ctx, ro_err) if ro_err else ro_note
    if route_options is not None and (ro_err := preflight_route_options(ctx, owner_words=owner_words, target_model=model, **ro_kw)):
        return refuse(ctx, ro_err)
    cited_out = cited_switch(ctx, model=model, owner_words=owner_words, scope=scope, project_id=project_id,
                             effort=effort, model_as_typed=model_as_typed)
    if route_options is not None and not cited_out.lstrip().startswith("⚠️"):
        ro_note, ro_err = commit_route_options(ctx, owner_words=owner_words, target_model=model, **ro_kw)
        return f"{cited_out}\n{f'⚠️ {ro_err}' if ro_err else ro_note}"
    return cited_out


def validate_subagent_route_options(
    raw_options: Any,
    *,
    route_spec: Mapping[str, Any],
    ctx: Any,
) -> Tuple[Optional[Dict[str, Any]], str, str]:
    """Validate ``route_options`` passed to ``schedule_subagent`` against the child's captured route.

    Returns ``(validated_dict, canonical_route, "")`` on success or ``(None, "", refusal)`` on failure.
    """
    from ouroboros.llm_routing import _resolve_or_provider, resolve_target
    from ouroboros.pricing import read_openrouter_endpoint_catalog
    from ouroboros.tools.control_models import cyber_pro as is_cyber_pro

    if route_spec.get("kind") != "api_model":
        return None, "", (
            "⚠️ no_serving_choice_on_lane: route_options applies only to OpenRouter API-model subagents "
            "(agent_session / subscription rows have no OpenRouter serving options)."
        )
    target_id = str(route_spec.get("target_id") or "").strip()
    parsed = parse_model_route(target_id, use_local=False)
    if not parsed.valid or parsed.kind != "openrouter":
        return None, "", (
            f"⚠️ no_serving_choice_on_lane: subagent route '{target_id}' ({parsed.kind or 'unknown'}) "
            "has no OpenRouter serving options."
        )
    try:
        validated = _parse_route_options_arg(raw_options)
    except RouteOptionsError as exc:
        return None, "", f"⚠️ {exc.code}: {exc.message}"
    canonical = canonical_route_key(target_id)
    if not validated:
        return {}, canonical, ""
    try:
        target = resolve_target(target_id)
    except Exception as exc:
        return None, "", f"⚠️ route_unavailable: could not resolve child route '{target_id}': {exc}"
    drive_root = canonical_data_root(ctx) if getattr(ctx, "drive_root", None) else None
    owner_floor = _resolve_or_provider(target.get("provider_routing"))
    owner_words_opts, _standing = resolve_standing_layers(canonical, drive_root=drive_root)
    catalog, _obs = read_openrouter_endpoint_catalog(target_id, allow_live_fetch=False)
    try:
        compose_openrouter_routing(
            model=target_id,
            owner_floor=owner_floor,
            owner_words_options=owner_words_opts,
            work_options=validated,
            cyber_pro=is_cyber_pro(ctx),
            catalog=catalog or None,
        )
    except RouteOptionsError as exc:
        return None, "", f"⚠️ {exc.code}: {exc.message}"
    return validated, canonical, ""


def attach_subagent_route_options(
    ctx: Any,
    fields: Mapping[str, Any],
    route_spec: Mapping[str, Any],
    configured_subagent: Dict[str, Any],
) -> Tuple[Dict[str, Any], str]:
    """Validate and attach optional ``route_options`` onto a child's ``configured_subagent`` snapshot."""
    if "route_options" not in fields:
        return configured_subagent, ""
    validated_ro, ro_route, ro_err = validate_subagent_route_options(
        fields["route_options"], route_spec=route_spec, ctx=ctx,
    )
    if ro_err:
        return configured_subagent, ro_err
    if validated_ro:
        return {**configured_subagent, "route_options": validated_ro, "route_options_route": ro_route}, ""
    return configured_subagent, ""
