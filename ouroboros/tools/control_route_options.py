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

import json
from typing import Any, Dict, Mapping, Optional, Tuple

from ouroboros.openrouter_routing import (
    RouteOptionsError,
    admitted_endpoints,
    catalog_quantization_summary,
    compose_openrouter_routing,
    merge_owner_words_layers,
    validate_openrouter_route_options,
)
from ouroboros.provider_models import parse_model_route
from ouroboros.serving_preferences import (
    canonical_route_key,
    clear_serving_preference,
    resolve_standing_layers,
    save_serving_preference,
    set_work_route_choice,
    work_route_state,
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


def _active_processing_mode(ctx: Any, target: Mapping[str, Any], model: str, *, role: str = "") -> str:
    """The work's dispatch tier on this exact OpenRouter connection, not a flat metadata hint."""
    from ouroboros.model_slots import (acting_model_role, processing_on_target, send_processing_options,
                                      task_model_binding)
    from ouroboros.transport_custody import processing_transport_modes

    meta = getattr(ctx, "task_metadata", None)
    role = acting_model_role(ctx, model_role=role) or task_model_binding({"task_metadata": meta})[0]
    options = send_processing_options(meta, model, False, role)
    tier = processing_on_target(target, options["processing_preference"], options.get("processing_connection"))
    return tier if tier and tier in (processing_transport_modes(target) or ()) else ""


def _notify_route_preferences_changed(ctx: Any) -> None:
    """Ask open UI windows to re-read Costs -> Provider preferences via existing ``ui_preferences_changed``."""
    msg = {"type": "ui_preferences_changed", "keys": ["route_preferences"]}
    event_queue = getattr(ctx, "event_queue", None)
    try:
        if event_queue is not None:
            event_queue.put_nowait(msg)
            return
        from ouroboros.gateway.ws import broadcast_ws_sync

        broadcast_ws_sync(msg)
    except Exception:
        pass


def _is_main_route(ctx: Any, canonical: str, target_model: str = "") -> bool:
    """Whether ``canonical`` is Main's route or this integrating focus's active/primary route."""
    from ouroboros import route_choice
    from ouroboros.lead_fact import is_integrating_focus

    if not is_integrating_focus(ctx):
        return False
    candidates = {
        canonical_route_key(str(target_model or "")),
        canonical_route_key(str(getattr(ctx, "active_model_override", None) or "")),
        canonical_route_key(str(getattr(ctx, "active_model", "") or "")),
    }
    primary = getattr(ctx, "primary_route", None)
    if isinstance(primary, Mapping) and primary.get("model") and not primary.get("use_local"):
        candidates.add(canonical_route_key(str(primary.get("model") or "")))
    try:
        main_model, main_local = route_choice.following_route("main")
        if main_model and not main_local:
            candidates.add(canonical_route_key(main_model))
    except Exception:
        pass
    candidates.discard("")
    return canonical in candidates


def _active_reply_ceiling_check(
    route_model: str,
    target: Mapping[str, Any],
    *,
    baseline_routing: Mapping[str, Any],
    proposed_routing: Mapping[str, Any],
    drive_root: Any,
    is_main_focus: bool,
    processing_mode: str | None = None,
    catalog: Any = None,
) -> Optional[str]:
    """Mandatory R3 guard: verify proposed routing does not shrink Main's proven output ceiling below baseline."""
    if not is_main_focus:
        return None
    from ouroboros.context_budget import MAIN_REPLY_CEILING_TOKENS, MAIN_REPLY_RESERVE_TOKENS, main_reply_ceiling
    from ouroboros.openrouter_serving_fit import ORDINARY_CHAT_PARAMETERS
    from ouroboros.pricing import _read_endpoint_catalog
    from ouroboros.response_limits import resolve_response_limit

    cap = target.get("capability_route") if isinstance(target.get("capability_route"), Mapping) else {}
    limit = resolve_response_limit(
        drive_root,
        provider="openrouter",
        model=str(cap.get("model") or route_model),
        base_url=str(cap.get("dispatch_base_url") or target.get("base_url") or cap.get("base_url") or ""),
        allow_fetch=False,
    )
    current = dict(target) if processing_mode is None else {**target, "processing_preference": processing_mode}
    if catalog is None:
        catalog = _read_endpoint_catalog(route_model, allow_live_fetch=False)

    def main_proof(routing):  # No next request's optional fields are known here.
        owner = limit.main_owner_maximum(current, dict(routing), catalog=catalog, parameters=ORDINARY_CHAT_PARAMETERS)
        proven = owner or limit.proven_output_tokens(current, dict(routing), catalog=catalog)
        return proven, main_reply_ceiling(MAIN_REPLY_RESERVE_TOKENS, proven, True, owner=bool(owner))

    (base_proven, base_ceil), (prop_proven, prop_ceil) = main_proof(baseline_routing), main_proof(proposed_routing)
    # Catch BOTH 131k -> 65k ceiling drops AND raw proven drops below MAIN_REPLY_CEILING_TOKENS (e.g. 65k -> 8k).
    if base_proven > 0 and (
        prop_ceil < base_ceil
        or (prop_proven < base_proven and prop_proven < MAIN_REPLY_CEILING_TOKENS)
    ):
        return (
            f"would_lower_reply_ceiling: proposed route_options would lower Main's proven reply ceiling "
            f"from {min(base_proven, base_ceil):,} to {prop_proven:,} tokens "
            f"(baseline proven={base_proven:,}, proposed proven={prop_proven:,}). "
            "Cite owner_words or adjust the provider pool."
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
    target_role: str = "",
    dry_run: bool = False,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Validate and apply ``route_options`` for ``switch_model``.

    Returns ``(receipt_dict, "")`` on success or ``(None, refusal_message)`` on failure.
    Validates everything before mutating context or standing storage; pass ``dry_run=True``
    for pre-flight validation ahead of a combined model/effort mutation.
    """
    from ouroboros.lead_fact import is_integrating_focus
    from ouroboros.llm_routing import _resolve_or_provider, openrouter_host_pins, resolve_target
    from ouroboros.owner_words import cited_owner_basis
    from ouroboros.pricing import read_openrouter_endpoint_catalog
    from ouroboros.serving_preferences import _settings_digest_pinned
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
    pending_model = getattr(ctx, "active_model_override", None)
    effective_route = str(route or target_model or pending_model or getattr(ctx, "active_model", "") or "").strip()
    if route:
        effective_local = False
    elif target_model:
        effective_local = bool(target_local)
    else:
        ov_local = getattr(ctx, "active_use_local_override", None)
        effective_local = bool(ov_local if ov_local is not None else getattr(ctx, "active_use_local", False))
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
    verified_basis: Optional[Dict[str, Any]] = None
    if str(owner_words or "").strip():
        basis, err = cited_owner_basis(ctx, owner_words, call_speech=True)
        if err or not basis:
            return None, f"⚠️ owner_words_unverified: {err}"
        verified_owner = True
        verified_basis = dict(basis) if isinstance(basis, Mapping) else None

    if scope_norm == "standing":
        if _settings_digest_pinned():
            return None, (
                "⚠️ settings_pinned: Standing route preference writes are disabled while "
                "OUROBOROS_SETTINGS_SHA256 pins this run."
            )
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
    else:
        # Work-scoped verified owner_words on this exact route cannot be replaced or cleared by an uncited call.
        current = work_route_state(ctx).choice(canonical)
        if current is not None and current.by == "owner_words" and current.options and not verified_owner:
            return None, (
                f"⚠️ owner_words_protected: work-local route preference on '{canonical}' was set from owner_words; "
                "cite owner_words to replace or clear it."
            )

    try:
        target = resolve_target(effective_route)
    except Exception as exc:
        return None, f"⚠️ route_unavailable: could not resolve '{effective_route}': {exc}"

    owner_floor = _resolve_or_provider(target.get("provider_routing"))
    try:
        existing_owner_words, existing_standing = resolve_standing_layers(canonical, drive_root=drive_root)
    except RouteOptionsError as exc:
        return None, f"⚠️ {exc.code}: {exc.message}"
    if scope_norm == "standing" and existing_owner_words and not verified_owner:
        return None, (
            f"⚠️ owner_words_protected: standing preference on '{canonical}' was set from owner_words; "
            "cite owner_words to replace or clear it, or let your human clear it in Costs -> Provider preferences."
        )
    catalog, observed_at = read_openrouter_endpoint_catalog(effective_route, allow_live_fetch=False)
    # Use the pending return's role only for its own target; an explicit different standing route is separate.
    ctx_msgs = getattr(ctx, "messages", None)
    host_pins = openrouter_host_pins(effective_route, ctx_msgs if isinstance(ctx_msgs, list) else [])
    role = ""
    if not route or canonical == canonical_route_key(target_model or pending_model or ""):
        if target_model:
            role = target_role
        elif pending_model:
            role = getattr(ctx, "active_role_override", None) or ""
    proc_mode = _active_processing_mode(ctx, target, effective_route, role=role)

    # Compose baseline vs proposed to verify floors, suffixes, quantization, and R3 output ceiling BEFORE mutating.
    try:
        baseline = compose_openrouter_routing(
            model=effective_route,
            host_pins=host_pins,
            owner_floor=owner_floor,
            owner_words_options=existing_owner_words,
            standing_options=None if scope_norm == "standing" else existing_standing,
            cyber_pro=cyber,
            catalog=catalog or None,
            processing_mode=proc_mode,
        )
        if verified_owner and clearing and scope_norm == "standing":
            proposed_owner_words = None
        elif verified_owner and not clearing and scope_norm == "work":
            proposed_owner_words = merge_owner_words_layers(existing_owner_words, validated)
        elif verified_owner and not clearing:
            proposed_owner_words = validated
        else:
            proposed_owner_words = existing_owner_words
        proposed_standing = (
            (None if (clearing or verified_owner) else validated)
            if scope_norm == "standing"
            else existing_standing
        )
        # Work-scoped verified owner_words pass {} (not None) to suppress mind standing so mind cannot veto owner_words.
        proposed_work = (
            None
            if scope_norm == "standing"
            else ({} if (clearing or verified_owner) else validated)
        )
        proposed = compose_openrouter_routing(
            model=effective_route,
            host_pins=host_pins,
            owner_floor=owner_floor,
            owner_words_options=proposed_owner_words,
            standing_options=proposed_standing,
            work_options=proposed_work,
            cyber_pro=cyber,
            catalog=catalog or None,
            processing_mode=proc_mode,
        )
    except RouteOptionsError as exc:
        return None, f"⚠️ {exc.code}: {exc.message}"

    if not cyber and not verified_owner and not clearing:
        is_main = _is_main_route(ctx, canonical, target_model=target_model)
        r3_err = _active_reply_ceiling_check(
            effective_route,
            target,
            baseline_routing=baseline.provider,
            proposed_routing=proposed.provider,
            drive_root=drive_root,
            is_main_focus=is_main,
            processing_mode=proc_mode,
            catalog=catalog,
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
                saved_record = clear_serving_preference(
                    canonical, allow_owner_clear=verified_owner, drive_root=drive_root,
                )
            else:
                saved_record = save_serving_preference(
                    canonical,
                    validated,
                    by="owner_words" if verified_owner else "mind",
                    why=why,
                    task_id=str(getattr(ctx, "task_id", "") or ""),
                    owner_words=owner_words if verified_owner else "",
                    owner_words_basis=verified_basis,
                    enforce_owner_protection=True,
                    drive_root=drive_root,
                )
        except RouteOptionsError as exc:
            return None, f"⚠️ {exc.code}: {exc.message}"
        _notify_route_preferences_changed(ctx)
    else:
        # This route's entry only: {} opts this work out of mind's standing layer (and a parent's attached
        # options); other routes keep theirs, owner words with the basis they cite.
        owned = verified_owner and not clearing
        set_work_route_choice(ctx, canonical, {} if clearing else validated,
                              by="owner_words" if owned else "mind", basis=verified_basis if owned else None)

    admitted = admitted_endpoints(catalog, proposed.provider, processing_mode=proc_mode, model=effective_route) if catalog else None
    quant_summary = catalog_quantization_summary(catalog, admitted) if catalog else {"catalog_complete": False}
    empirical_recent: Optional[Dict[str, Any]] = None
    if drive_root:
        try:
            from ouroboros.route_inspection import _empirical_route_stats

            usage_model = str(target.get("usage_model") or "")
            resolved_model = str(target.get("resolved_model") or parsed.model or effective_route)
            cands = ((usage_model or f"openrouter@{parsed.connection}::{resolved_model}",)
                     if parsed.connection else tuple(dict.fromkeys(m for m in (usage_model, resolved_model, effective_route) if m)))
            stats = _empirical_route_stats(
                drive_root, provider="openrouter", model_candidates=cands,
                period="24h", connection=parsed.connection or "default",
            )
            if stats.get("available") and (stats.get("calls") or stats.get("failure_causes")):
                empirical_recent = {
                    "period": "24h",
                    "calls": stats.get("calls", 0),
                    "accepted_calls": stats.get("accepted_calls", 0),
                    "failed_calls": stats.get("failed_calls", 0),
                    "failure_causes": stats.get("failure_causes", [])[:5],
                }
        except Exception:
            empirical_recent = None

    receipt: Dict[str, Any] = {
        "ok": True,
        "scope": scope_norm,
        "action": "cleared" if clearing else "applied",
        "route": canonical,
        "by": "owner_words" if verified_owner else "mind",
        "effective_routing": proposed.provider,
        "provenance": proposed.provenance,
        "quantization": quant_summary,
        "checked_scope": "public_endpoint_catalog",
        "scope_note": (
            "Checked against OpenRouter's public endpoint catalog; account guardrails, "
            "BYOK balances, and per-key limits appear only in real sends."
        ),
        **({"empirical_recent": empirical_recent} if empirical_recent else {}),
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
                                        scope: str, project_id: Any, effort: str, model_as_typed: bool,
                                        ro_kw: Mapping[str, Any], match_model: str = "") -> str:
    """Handle ``owner_words`` / non-work ``scope`` in ``switch_model`` with pre-flight ``route_options`` validation.

    The options are checked against the route the switch will choose, resolved as the switch resolves it
    (``control_models.resolve_model``: its lane, an id it refuses), before anything changes. A room or new work
    that follows Main has no route of its own: options for it need an explicit ``route``. Only an applied switch
    saves them; a requested, refused or unconfirmed one says so (#4951)."""
    route_options = ro_kw.get("route_options")
    ro_scope = str(ro_kw.get("route_scope") or "work").strip().lower()
    if route_options is not None and not (model or effort or scope != "work" or project_id):
        ro_note, ro_err = commit_route_options(ctx, owner_words=owner_words, **ro_kw)
        return refuse(ctx, ro_err) if ro_err else ro_note
    named, explicit = str(model or "").strip(), str(ro_kw.get("route") or "").strip()
    follows_main = scope in {"room", "new"} and named in {"", "main"}  # ``cited_switch_outcome``'s own sentinel
    nameless = follows_main or scope == "main" and not named
    if route_options is not None and nameless and (ro_scope == "work" or not explicit):
        return refuse(ctx, "invalid_route_scope: this choice names no route of its own (a room or new work that "
                           "follows Main, or no model), so route_options would bind nothing there; pass "
                           "route_scope='standing' with an explicit route, or name the model.")
    target = None
    if route_options is not None and not follows_main:
        from ouroboros.tools.control_models import resolve_model

        try:
            choice, _note = resolve_model(named, model_as_typed=model_as_typed)
            target = (choice["model"], bool(choice["use_local"]))
        except ValueError:
            pass  # the switch refuses this id itself, before any change, and the options stay unsaved
    if route_options is not None and (target or explicit) and (ro_err := preflight_route_options(
            ctx, owner_words=owner_words, target_model=target[0] if target else "",
            target_local=bool(target and target[1]), **ro_kw)):
        return refuse(ctx, ro_err)
    outcome = cited_switch(ctx, model=model, owner_words=owner_words, scope=scope, project_id=project_id,
                           effort=effort, model_as_typed=model_as_typed, match_model=match_model)
    if route_options is None:
        return outcome.text
    from ouroboros.tools.tool_result import ToolResult, _publish_tool_result, append_published_text

    if outcome.state != "applied":  # this switch's own typed outcome: a request or a refusal saves no options
        why = {"requested": "the model change is requested, not yet applied; send them again once it is confirmed",
               "unconfirmed": "whether the model choice was saved is not confirmed; read the current choice (and "
                              "this work's mailbox) before sending them again"}.get(
            outcome.state, "the model choice did not apply")
        return append_published_text(ctx, outcome.text, f"\nroute_options not saved: {why}.")
    chosen = outcome.model or (target[0] if target else "")
    ro_note, ro_err = commit_route_options(ctx, owner_words=owner_words, target_model=chosen,
                                           target_local=outcome.use_local, **ro_kw)
    if not ro_err:
        return append_published_text(ctx, outcome.text, f"\n{ro_note}")
    # Partial: the model choice above stands (no rollback over a choice that may already be newer); the
    # options were not saved, e.g. the catalogue changed after the preflight.
    return _publish_tool_result(ctx, ToolResult(
        status="error", code="TOOL_REPORTED_FAILURE",
        text=f"{outcome.text}\n⚠️ route_options not saved ({ro_err}); the model choice above stands.",
        meta={"operation_outcome": "completed", "model_choice": "applied", "route_options": "not_saved"}))


def validate_subagent_route_options(
    raw_options: Any,
    *,
    route_spec: Mapping[str, Any],
    ctx: Any,
    processing_mode: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], str, Dict[str, Any], str]:
    """Validate ``route_options`` passed to ``schedule_subagent`` against the child's captured route.

    ``processing_mode`` is the tier the child's own sends ask (``subagent_runtime.run_processing`` of its snapshot);
    without one, the scheduling work's. Returns ``(validated_dict, canonical_route, quantization_summary, "")`` on
    success or ``(None, "", {}, refusal)`` on failure.
    """
    from ouroboros.llm_routing import _resolve_or_provider, openrouter_host_pins, resolve_target
    from ouroboros.pricing import read_openrouter_endpoint_catalog
    from ouroboros.tools.control_models import cyber_pro as is_cyber_pro

    target_id = str(route_spec.get("target_id") or "").strip()
    try:
        _require_serving_lane(route_spec)
        validated = _parse_route_options_arg(raw_options)
    except RouteOptionsError as exc:
        return None, "", {}, f"⚠️ {exc.code}: {exc.message}"
    canonical = canonical_route_key(target_id)
    try:
        target = resolve_target(target_id)
    except Exception as exc:
        return None, "", {}, f"⚠️ route_unavailable: could not resolve child route '{target_id}': {exc}"
    drive_root = canonical_data_root(ctx) if getattr(ctx, "drive_root", None) else None
    owner_floor = _resolve_or_provider(target.get("provider_routing"))
    catalog, _obs = read_openrouter_endpoint_catalog(target_id, allow_live_fetch=False)
    host_pins = openrouter_host_pins(target_id, [])
    proc_mode = _active_processing_mode(ctx, target, target_id) if processing_mode is None else str(processing_mode).strip()
    try:
        owner_words_opts, _standing = resolve_standing_layers(canonical, drive_root=drive_root)
        composed = compose_openrouter_routing(
            model=target_id,
            host_pins=host_pins,
            owner_floor=owner_floor,
            owner_words_options=owner_words_opts,
            work_options=validated,
            cyber_pro=is_cyber_pro(ctx),
            catalog=catalog or None,
            processing_mode=proc_mode,
        )
    except RouteOptionsError as exc:
        return None, "", {}, f"⚠️ {exc.code}: {exc.message}"
    admitted = admitted_endpoints(catalog, composed.provider, processing_mode=proc_mode, model=target_id) if catalog else None
    quant_summary = catalog_quantization_summary(catalog, admitted) if catalog else {"catalog_complete": False}
    return validated, canonical, quant_summary, ""


def _require_serving_lane(route_spec: Mapping[str, Any]) -> None:
    """Raise ``RouteOptionsError("no_serving_choice_on_lane")`` for a child lane without OpenRouter serving options."""
    if route_spec.get("kind") != "api_model":
        raise RouteOptionsError("no_serving_choice_on_lane", (
            "route_options applies only to OpenRouter API-model subagents "
            "(agent_session / subscription rows have no OpenRouter serving options)."))
    from ouroboros.subagent_runtime import configured_actor_route

    target_id = str(route_spec.get("target_id") or "").strip()
    model, local = configured_actor_route({"route": route_spec}, {})  # the lane dispatch runs, `` (local)`` included
    parsed = parse_model_route(model, use_local=local)
    if parsed.local or not parsed.valid or parsed.kind != "openrouter":
        raise RouteOptionsError("no_serving_choice_on_lane", (
            f"subagent route '{target_id}' ({parsed.kind or 'unknown'}) has no OpenRouter serving options."))


def _asks_nothing(raw: Any) -> bool:
    """Whether a child's ``route_options`` is ``{}`` (or its JSON text): the opt-out, or nothing on another lane."""
    try:
        return _parse_route_options_arg(raw) == {}
    except RouteOptionsError:
        return False


def child_serving_note(configured: Any) -> str:
    """The schedule result's line for options a child carries from its start, ``""`` when it carries none: an
    opt-out says what it drops and what still binds, never a bare ``{}`` (#4951)."""
    if not isinstance(configured, Mapping) or "route_options" not in configured:
        return ""
    options = configured.get("route_options")
    summary = configured.get("route_options_quantization")
    summary = summary if isinstance(summary, Mapping) else {}
    effect = ("this child drops only my standing serving choice for its route" if options == {} else
              "for this child alone, over my standing serving choice for its route")
    bits = [f"route_options={json.dumps(options, ensure_ascii=False, sort_keys=True)} ({effect}; Settings, "
            "my human's words and host pins still bind)"]
    if summary.get("catalog_complete"):
        admitted = ", ".join(summary.get("admitted_formats") or []) or "none"
        excluded = ", ".join(summary.get("excluded_formats") or []) or "none"
        bits.append(f"quantizations admitted=[{admitted}] excluded=[{excluded}]")
    return "\nServing: " + "; ".join(bits)


def attach_subagent_route_options(
    ctx: Any,
    fields: Mapping[str, Any],
    route_spec: Mapping[str, Any],
    configured_subagent: Dict[str, Any],
) -> Tuple[Dict[str, Any], str]:
    """Validate and attach a child's optional ``route_options`` onto its snapshot (#4951).

    Omission, null and a blank string inherit: a filled form's default never opts out. On an OpenRouter child
    ``{}`` is the deliberate opt-out from the mind's standing choice for that route (Settings, owner words and
    host pins still bind; the schedule result names it); on any other lane ``{}`` changes nothing and other
    options are refused before any start."""
    raw = fields.get("route_options")
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return configured_subagent, ""
    try:
        _require_serving_lane(route_spec)
    except RouteOptionsError as exc:
        return configured_subagent, ("" if _asks_nothing(raw) else f"⚠️ {exc.code}: {exc.message}")
    from ouroboros.subagent_runtime import run_processing

    validated_ro, ro_route, quant_summary, ro_err = validate_subagent_route_options(
        raw, route_spec=route_spec, ctx=ctx, processing_mode=run_processing(configured_subagent),
    )
    if ro_err:
        return configured_subagent, ro_err
    return {
        **configured_subagent,
        "route_options": validated_ro if validated_ro is not None else {},
        "route_options_route": ro_route,
        "route_options_quantization": quant_summary,
    }, ""
