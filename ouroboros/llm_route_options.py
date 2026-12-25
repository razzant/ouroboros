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
