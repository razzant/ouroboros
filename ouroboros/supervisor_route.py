"""Frozen cognition for a configured session's supervising Ouroboros child.

The leaf owns ``configured_subagent``; its supervisor owns schema 2 of the
existing ``parent_cognitive_route``. Neither dispatch nor restore reselects a
roster row. An empty account is captured Auto intent, never an observed account.
``follows_role`` names the role a following parent handed down (the nanny
follows it live, ``route_choice``); a frozen model is the parent's own choice.
"""

from __future__ import annotations

import copy
from typing import Any, Mapping

_INHERIT = object()


def cognitive_parent_context(ctx: Any = None, task: Any = None, *, room: str | None = None) -> Any:
    """A live conversation's supervisor follows the room's ordinary cognitive route.

    The transport model is the speaking parent's route, not a cognition choice. An owner call's supervisor takes
    the model ordinary new work in its current room starts on (``_call_room_choice``): the Project's or
    the Main chat's own, as a text turn there hands it down. A room following Main, a Presence or other autonomous
    call, a chat no room names or an unreadable room follows the call's opening role. ``room`` is the Project a
    caller already read for the work it prepares (``control_scheduling._child_project``; ``""``: none): the call is
    then judged in that room, never read again, so a move mid-assignment cannot split a request from its supervisor.
    Explicit supervisor rows are selected separately. Text turns retain their actual send binding unchanged.
    """
    from types import SimpleNamespace
    from ouroboros.route_choice import LEAD_ROLE, explicit, following, following_route, opening_role

    task = task if isinstance(task, dict) else {}
    metadata = (task.get("task_metadata") or task.get("metadata")
                or getattr(ctx, "task_metadata", None) or {})
    if (metadata.get("execution_transport") or {}).get("kind") != "live_conversation":
        return ctx
    role = opening_role(SimpleNamespace(task_metadata=metadata))
    saved = _call_room_choice(ctx, task, metadata, room)
    if saved and saved.get("kind") == "model":
        # The room's own model, with its fit role and Auto account as a turn carrying it (``task_model_binding``).
        model, local, choice, role = saved["model"], saved["use_local"], explicit("room"), LEAD_ROLE
    else:
        (model, local), choice = following_route(role), following(role)
    return SimpleNamespace(task_metadata={key: value for key, value in metadata.items()
                                         if key not in {"model", "use_local_model", "execution_transport"}},
        active_model=model, active_use_local=local,
        active_effort=getattr(ctx, "active_effort", "") or metadata.get("reasoning_effort", ""),
        context_fit_plan=SimpleNamespace(model_role=role), route_choice=choice,
        model_wait_context=getattr(ctx, "model_wait_context", None))  # the owner's wait-card replacement carries over


def _call_room_choice(ctx: Any, task: dict, metadata: dict, room: str | None = None) -> dict | None:
    """An owner call's saved room choice from its canonical room (``room`` when its caller already read it), or None
    (a Presence, scheduled or autonomous call, no named room, an unreadable one)."""
    import logging

    from ouroboros.composer_cognition import ordinary_model_choice, saved_choice
    from ouroboros.settings_integrity import SettingsIntegrityError, _actor_project, _actor_scope
    from ouroboros.store import StoreError

    root = task.get("drive_root") or getattr(ctx, "drive_root", None)
    if not root:
        return None
    record = {**task, "metadata": metadata,
              "id": task.get("id") or getattr(ctx, "task_id", ""),
              "chat_id": task.get("chat_id") or metadata.get("chat_id") or getattr(ctx, "current_chat_id", None),
              "project_id": task.get("project_id") or metadata.get("project_id") or getattr(ctx, "project_id", "")}
    canonical_root, actor = _actor_scope(record, root)
    if actor["presence"] or actor["scheduled"] or actor["autonomous"]:
        return None
    try:
        project_id = _actor_project((canonical_root, actor)) if room is None else room
        if project_id or (not actor["project_id"] and actor["chat_id"] == 1):
            return ordinary_model_choice(saved_choice(canonical_root, project_id)["model_choice"])
        return None  # An unmapped room is not evidence about Main chat's own model.
    except (OSError, ValueError, SettingsIntegrityError, StoreError):
        logging.getLogger(__name__).warning("Call room's model unreadable; its supervisor follows Main", exc_info=True)
        return None


def validate_cognitive_route(raw: Any) -> dict:
    """Copy historical bindings unchanged; validate the complete v2 carrier."""
    from ouroboros.model_slots import normalize_call_tier
    from ouroboros.route_rules import APPROVAL_KEY
    from ouroboros.subagent_runtime import SubagentSelectionError, validate_subagent_snapshot

    route = copy.deepcopy(raw) if isinstance(raw, dict) else {}
    if route.get("schema", 1) == 1:
        return route
    required_strings = ("model", "effort", "source_role", "credential_profile_id", "processing_preference")
    try:
        if (type(route.get("schema")) is not int or route["schema"] != 2
                or any(not isinstance(route.get(key), str) for key in required_strings)
                or type(route.get("use_local_model")) is not bool
                or not route["source_role"]
                or route.get("chosen_by") not in ("inherited", "parent_fallback", "parent_switch", "delegator")
                or not isinstance(route.get("follows_role", ""), str)):
            raise ValueError("The complete schema-2 cognitive binding is required")
        route["processing_preference"] = normalize_call_tier(route["processing_preference"])
        if route["chosen_by"] == "delegator":
            selected = validate_subagent_snapshot(route.get("selected_supervisor_snapshot"))
            if selected["route"]["kind"] != "api_model":
                raise ValueError("A supervisor must be an API-model row")
            route["selected_supervisor_snapshot"] = selected
        elif "selected_supervisor_snapshot" in route:
            raise ValueError("An inherited route cannot claim a selected supervisor")
        if APPROVAL_KEY in route and (route["chosen_by"] == "delegator" or route.get("follows_role")
                                     or route["source_role"] != "lead" or route["use_local_model"]
                                     or not isinstance(route[APPROVAL_KEY], str)):
            raise ValueError("Only a frozen parent lead can carry its routing approval")
    except (ValueError, TypeError) as exc:
        raise SubagentSelectionError("invalid_parent_cognitive_route", str(exc)) from exc
    return route


def supervisor_binding(task: dict) -> tuple[dict, str]:
    """The new supervisor's frozen intent and own billing role, or legacy silence."""
    metadata = task.get("task_metadata", task.get("metadata", {}))
    metadata = metadata if isinstance(metadata, dict) else {}
    actor = task.get("configured_subagent", metadata.get("configured_subagent")) or {}
    raw = task.get("parent_cognitive_route", metadata.get("parent_cognitive_route")) or {}
    if (not isinstance(actor, dict) or (actor.get("route") or {}).get("kind") != "agent_session"
            or not isinstance(raw, dict) or raw.get("schema", 1) == 1):
        return {}, ""
    route = validate_cognitive_route(raw)
    selected = route.get("selected_supervisor_snapshot") or actor
    return route, f"subagent:{selected['selected_subagent_id']}"


def capture_cognitive_route(ctx: Any, actor: dict, settings: dict, *, supervisor: Any = _INHERIT) -> dict:
    """Resolve an explicit row or freeze the parent's actual send binding once."""
    from ouroboros.route_choice import live_route_scope
    from ouroboros.subagent_runtime import SubagentSelectionError, select_subagent_snapshot

    if supervisor is not _INHERIT:
        if not isinstance(supervisor, str) or not supervisor.strip():
            raise SubagentSelectionError("supervisor_selection_required", "supervisor must name an enabled API-model row.")
        if actor["route"]["kind"] != "agent_session":
            raise SubagentSelectionError("supervisor_inapplicable", "Only an Agent-session child has a separate supervisor.")
        try:
            # A named supervisor row is a new helper too: its model runs where that agent runs, as its start with no
            # request would (``remote_placement``), and without a tier of its own it takes the work's there.
            from ouroboros.remote_placement import place_delegated

            selected, _ = select_subagent_snapshot(settings, subagent_id=supervisor)
            selected = with_work_tier(ctx, place_delegated(ctx, selected), settings)
        except SubagentSelectionError as exc:
            raise SubagentSelectionError(exc.code.replace("subagent", "supervisor"), exc.detail) from exc
        except ValueError as exc:  # its placement cannot be read: refused, never run on this Mac in its place
            raise SubagentSelectionError("supervisor_placement_unreadable", str(exc)) from exc
        return _selected_cognition(ctx, selected, settings)
    with live_route_scope():
        return _inherited_cognition(ctx, settings)


def _selected_cognition(ctx: Any, selected: dict, settings: dict) -> dict:
    from ouroboros.provider_models import model_has_credentials_in_settings
    from ouroboros.route_spec import RouteSpec, model_named_effort
    from ouroboros.runtime_mode_policy import effort_range_binds
    from ouroboros.settings_scales import choose_effort, effort_range
    from ouroboros.subagent_runtime import SubagentSelectionError, configured_actor_route, run_processing

    route = selected["route"]
    if route["kind"] != "api_model":
        raise SubagentSelectionError("supervisor_requires_api_model", "An Agent-session row cannot supply supervisor cognition; select an API-model row.")
    target = route["target_id"]
    if not model_has_credentials_in_settings(target, settings):
        raise SubagentSelectionError("supervisor_credentials_unavailable", "The selected supervisor's exact provider route has no configured credentials.")
    effort, _ = choose_effort(
        "", pin=selected.get("effort"), model_named=model_named_effort(RouteSpec("api_model", target)),
        binds=effort_range_binds(getattr(ctx, "task_metadata", None)), rng=effort_range(),
        primary=work_effort(ctx))  # an Auto supervisor starts where its work runs, like every Auto helper
    model, local = configured_actor_route(selected, {})
    return validate_cognitive_route({
        "schema": 2, "model": model,
        "effort": effort, "use_local_model": local,
        "source_role": f"subagent:{selected['selected_subagent_id']}",
        "credential_profile_id": str(route.get("credential_profile_id") or ""),
        "processing_preference": run_processing(selected),
        **processing_source(selected),
        "chosen_by": "delegator", "selected_supervisor_snapshot": selected,
    })


def work_effort(ctx: Any) -> str:
    """The level the delegating work itself runs at: what its inherited cognition records and an Auto helper of it
    starts from (``choose_effort(primary=...)``), read live by a direct start and captured once on a queued row
    (``work_effort``), so a supervisor its delegator chose keeps its own level beside it."""
    ctx = cognitive_parent_context(ctx)
    return str(getattr(ctx, "active_effort", "") or (getattr(ctx, "task_metadata", None) or {}).get("reasoning_effort")
               or "")


def _delegating_metadata(ctx: Any) -> Mapping:
    """Main chat's exact confirmation serves only the root. The role and work have independent choices."""
    from ouroboros.route_choice import PROCESSING_KEY

    metadata = getattr(ctx, "task_metadata", None)
    if not isinstance(metadata, Mapping):
        return {}
    choice = metadata.get(PROCESSING_KEY)
    return {**metadata, PROCESSING_KEY: None} if isinstance(choice, Mapping) and "route" in choice else metadata


def _parent_tier(task, role, route, options):
    """Capture the API condition with the tier. The SDK account can change without a Settings write."""
    from ouroboros.model_slots import send_processing_options, task_processing_preference
    from ouroboros.provider_connections import api_connection_for_model

    if route and api_connection_for_model(*route[:2]):
        options.update(send_processing_options(task["task_metadata"], *route[:2], role, account=""))
        return options["processing_preference"]
    return task_processing_preference(task, model_role=role, route=route)


def _inherited_cognition(ctx: Any, settings: dict, helper_route: tuple = (), options: dict | None = None) -> dict:
    """The parent's actual send binding, with its route choice: a parent following its role hands the role
    down (``follows_role``, the nanny follows it live); a parent on its own route (``switch_model``, a
    wait-card choice) hands a frozen ``parent_switch``. An emergency fallback answers the parent only:
    children inherit its primary (or follow its role). Historical ``parent_fallback`` bindings remain readable.
    Its tier is what the parent asks on that binding, or hands to a helper placed on ``helper_route``."""
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, model_role_option, task_model_binding, task_model_role
    from ouroboros.provider_models import claudexor_engine, provider_for_model
    from ouroboros.route_choice import LEAD_KEY, LEAD_ROLE, following_route, follows, lead_snapshot, opening_choice
    from ouroboros.route_rules import APPROVAL_KEY, SOURCE

    ctx = cognitive_parent_context(ctx)
    metadata = _delegating_metadata(ctx)
    plan = getattr(ctx, "context_fit_plan", None)
    waiter = getattr(ctx, "model_wait_context", None)
    overrides = getattr(waiter, "overrides", None) or {}
    task = {"task_metadata": metadata}
    role = task_model_role(task, context_fit_plan=plan)
    choice = getattr(ctx, "route_choice", None)
    followed = follows(choice)
    # Older parents can carry only the fit role; current parents record the
    # adopted fallback as an explicit choice. Neither is a child's own route.
    primary = None
    if ((isinstance(choice, dict) and choice.get("source") == "fallback")
            or (not isinstance(choice, dict) and role.startswith("fallback:"))):
        followed = follows(opening_choice(ctx))
        if not followed:
            primary = getattr(ctx, "primary_route", None)
    if followed:
        role, pin = followed, None
        model, local = following_route(role)
    elif primary and primary.get("model"):
        model, local = str(primary["model"]), bool(primary.get("use_local"))
        role, pin = task_model_binding(task, overrides=overrides, send_route=(model, local))
    else:
        live = overrides.get(role) or {}
        model = str(live.get("model", getattr(ctx, "active_model", "") or metadata.get("model") or ""))
        local = bool(live.get("use_local", getattr(ctx, "active_use_local", metadata.get("use_local_model", False))))
        _, pin = task_model_binding(task, context_fit_plan=plan, overrides=overrides, send_route=(model, local))
    if pin is None:
        pin = model_role_option(MODEL_ACCOUNTS_KEY, role, settings=settings, model=model, use_local=local)
    if provider_for_model(model, use_local=local) != "claudexor":
        pin = ""
    chosen_by = "parent_switch" if isinstance(choice, dict) and not followed else "inherited"
    # A supervisor handing its own cognition down (a second level) hands the ordinary role that cognition is judged in
    # (``remote_recipients._agent_purpose``), never its own row's name, which names no consent. A supervisor its
    # delegator chose keeps its row: the engine trust that row was placed on is its own, never its helpers'.
    own, own_role = supervisor_binding(task)
    source = str(own["source_role"]) if own and role == own_role and own.get("chosen_by") != "delegator" else role
    proof = {}
    if source == LEAD_ROLE and not followed and not overrides.get(role) and claudexor_engine(model, use_local=local):
        lead = lead_snapshot(metadata.get(LEAD_KEY)) if role == LEAD_ROLE else None
        if lead and (lead["source"], lead["model"], lead["use_local"]) == (SOURCE, model, local):
            proof[APPROVAL_KEY] = str(metadata.get(APPROVAL_KEY) or "")
        elif role == own_role and own.get("model") == model and APPROVAL_KEY in own:
            proof[APPROVAL_KEY] = own[APPROVAL_KEY]
    target = helper_route or (model, local, str(pin or ""))
    options = {} if options is None else options
    tier = _parent_tier(task, role, target, options)
    return validate_cognitive_route({
        "schema": 2, "model": model,
        "effort": work_effort(ctx),
        "use_local_model": local, "source_role": source,
        "credential_profile_id": str(pin or ""),
        "processing_preference": tier, **({} if helper_route else _tier_source(tier, target, ctx, options, role)),
        "chosen_by": chosen_by, "follows_role": followed if chosen_by == "inherited" else "", **proof,
    })


_TIER_SOURCE = ("processing_chosen_on", "processing_connection", "processing_launch", "processing_recipient")


def processing_source(value: Any) -> dict:
    """Only the payer attested by the original writer can follow the choice."""
    return {key: copy.deepcopy(value[key]) for key in _TIER_SOURCE if key in value} if isinstance(value, dict) else {}


def _tier_source(tier: str, route: tuple, ctx: Any, options: dict, role: str = "") -> dict:
    """Keep a non-secret witness alongside a frozen preference. A later API key can have the same name."""
    from ouroboros.model_slots import ACCELERATED_TIERS, task_model_role
    from ouroboros.provider_connections import api_connection_for_model, live_processing_revision, settings_snapshot
    from ouroboros.provider_models import claudexor_engine
    from ouroboros.route_choice import follows, task_processing, witnessed_settings_snapshot

    if tier not in ACCELERATED_TIERS or not route[0]:
        return {}
    evidence = {"processing_chosen_on": list(route[:2])}
    metadata = _delegating_metadata(ctx)
    if actor := metadata.get("configured_subagent"):
        task = {"task_metadata": metadata}
        if not role:
            role = task_model_role(task, context_fit_plan=getattr(ctx, "context_fit_plan", None))
            if not role.startswith("fallback:"):
                role = follows(getattr(ctx, "route_choice", None)) or role
        if role.startswith("subagent:") or (role.startswith("fallback:") and tier == "ultrafast"):
            supervisor, own = supervisor_binding(task)
            # A named supervisor and the session it watches can hand down different choices.
            use_supervisor = supervisor and (role == own or role.startswith("fallback:"))
            return processing_source(supervisor if use_supervisor else actor)
    if tier == "ultrafast" and task_processing(metadata, route) != tier:
        # Only Main can supply Ultrafast without a work choice. Its model, lane and Auto/pin must all match.
        evidence["processing_chosen_on"] = list(route)
    if api_connection_for_model(*route[:2]):
        before = witnessed_settings_snapshot()
        revision = options.get("processing_connection", ("", ""))[0]
        if (not revision or (tier == "ultrafast" and not revision.startswith("api:"))
                or revision != live_processing_revision(route[0]) or before != settings_snapshot()):
            return {"processing_chosen_on": []}
        evidence["processing_connection"] = revision
    elif engine := claudexor_engine(route[0], use_local=route[1]):
        from ouroboros.remote_placement import processing_recipient

        evidence["processing_recipient"] = processing_recipient(engine)
    return evidence


def row_processing(row: Any, settings: dict, *, allow_env_fallback: bool = False) -> dict:
    """Row identity and authorship from the very selection, before the start places it."""
    from ouroboros.model_slots import resolve_processing_preference
    from ouroboros.remote_placement import agent_fast_source

    source = agent_fast_source(settings or {}, row.subagent_id) if row.processing_preference in ("", "fast") else {}
    if source:
        return {"processing_preference": "fast", "processing_explicit": True, **processing_source(source)}
    if not row.processing_preference:
        return {"processing_preference": resolve_processing_preference(
            settings=settings, allow_env_fallback=allow_env_fallback)}
    return {"processing_preference": row.processing_preference, "processing_explicit": True}


def agent_tier_on_route(tier: str, chosen: Any, target: Any) -> str:
    """A pair binds the payer. Only Main's Ultrafast carries a third part, its exact account choice."""
    from ouroboros.model_slots import tier_on_route

    if not (isinstance(target, (tuple, list)) and len(target) >= 2 and isinstance(target[1], bool)
            and isinstance(chosen, (list, tuple)) and len(chosen) in (2, 3) and isinstance(chosen[1], bool)):
        return ""
    if len(chosen) == 3 and (tier != "ultrafast" or not isinstance(chosen[2], str) or tuple(chosen) != tuple(target)):
        return ""
    return tier_on_route(tier, chosen, target)


def _api_condition(snapshot, tier, place, settings, revisions, document):
    """Check the chosen payer and return the condition the physical API request can actually prove."""
    from ouroboros.provider_connections import fast_payer, live_processing_revision, settings_snapshot
    from ouroboros.route_choice import live_route_scope, witnessed_settings_snapshot

    revision, launch = snapshot.get("processing_connection"), snapshot.get("processing_launch")
    expected = [part for part in (revision, launch) if part]
    if not expected:
        return ""
    if document is not None or revisions is not None:  # Settings GET judges only the file it opened.
        if revisions is None:
            return ""
        payer = fast_payer(place, revisions=revisions, settings=settings, document=document)
        return (revision or launch) if payer[2:] == expected else ""
    with live_route_scope():
        stamp = witnessed_settings_snapshot()
        current = live_processing_revision(place[0])
        if not launch and revision == current and (tier == "fast" or current.startswith("api:")):
            return current
        # The transport withholds its saved account even for a superseded launch variable. Check
        # which fields actually came from launch, then bind this send to that exact document.
        if tier != "fast" or not current.startswith("proc:") or not stamp:
            return ""
        payer = fast_payer(place, snapshot=stamp)
        return current if payer[2:] == expected and stamp == settings_snapshot() else ""


def actor_processing(snapshot: dict, route: Any = None, *, options: dict | None = None, settings=None,
                     revisions=None, document=None) -> str:
    """Resolve a placed row or a nanny on the actual send. A switch never rewrites its saved choice."""
    from ouroboros.model_slots import ACCELERATED_TIERS, normalize_call_tier
    from ouroboros.provider_connections import api_connection_for_model
    from ouroboros.provider_models import claudexor_engine

    tier = normalize_call_tier(snapshot.get("work_processing", snapshot.get("processing_preference")))
    if route is None:
        return tier
    if not tier and snapshot.get("processing_chosen_on"):  # the row's own Fast held by placement
        selected = snapshot.get("selected_supervisor_snapshot") or snapshot
        tier = normalize_call_tier(selected.get("processing_preference"))
    if tier not in ACCELERATED_TIERS:
        return tier
    target = route() if callable(route) else route
    if not agent_tier_on_route(tier, snapshot.get("processing_chosen_on"), target):
        return ""
    if api_connection_for_model(*target[:2]):
        revision = _api_condition(snapshot, tier, target[:2], settings, revisions, document)
        if not revision:
            return ""
        if options is not None:
            options["processing_connection"] = (revision, "")
    elif engine := claudexor_engine(target[0], use_local=target[1]):
        from ouroboros.remote_placement import processing_recipient

        recipient = snapshot.get("processing_recipient")
        if not recipient or recipient != processing_recipient(engine, settings):
            return ""
        if options is not None:
            options["processing_connection"] = ("remote:" + recipient, "")
    return tier


def with_work_tier(ctx: Any, snapshot: dict, settings: dict | None, prior: Any = None) -> dict:
    """A new helper's placed row with the tier its run asks (owner 13.11): a row without a tier of its own takes the
    work's as that work would ask it where the helper runs (``work_tier``), a resolved ``""`` included; a row with one
    keeps it. A ``continue_from`` keeps the tier its session was captured with (``inherited_processing``).
    It rides beside the row's identity as ``work_processing`` (only where it differs), so the row's history and
    statistics (``subagent_history.execution_identity``) stay its own, and a started helper never changes afterwards."""
    from ouroboros.delegate_continuation import inherited_processing
    from ouroboros.remote_placement import payment_route
    from ouroboros.route_choice import live_route_scope

    route = payment_route(snapshot["route"])
    captured = inherited_processing(prior, route) if prior is not None else None
    with live_route_scope():
        result = dict(snapshot)
        explicit = result.pop("processing_explicit", False)
        if captured is None and (explicit or settings is None):  # an assigned nanny reuses its frozen snapshot
            tier = actor_processing(result, route)
        else:
            options = {}
            tier = captured if captured is not None else work_tier(ctx, settings, route, options)
            for key in _TIER_SOURCE:
                result.pop(key, None)
            if captured is not None:
                result.update(processing_source(getattr(prior, "processing_source", None)))
            elif tier is None:
                tier = actor_processing(result, route)
            else:
                result.update(_tier_source(tier, route, ctx, options))
        if captured is not None or tier != result.get("processing_preference", ""):
            result["work_processing"] = tier
        else:
            result.pop("work_processing", None)
        return result


def work_tier(ctx: Any, settings: dict, route: tuple | None = None, options: dict | None = None) -> str | None:
    """What this work asks on ``route``, where a new helper without a tier of its own runs (owner 13.11, 17:22): the
    work's own carrier, else the default resolution (Main's tier for a work that follows Main, a helper's own run
    tier, a fallback row's while the work runs on it; a nanny's model still inherits the primary). Whichever it is, a
    Fast or Ultrafast reaches the helper only on the payment source it was chosen on (``model_slots.tier_on_route``):
    elsewhere ``""``, the ordinary mode. ``None`` when the work's binding cannot be read: the helper keeps its row's
    resolution."""
    from ouroboros.model_slots import task_model_role
    from ouroboros.route_choice import processing_for_send

    options = {} if options is None else options
    carried, connection = processing_for_send(_delegating_metadata(ctx), route)
    if carried:
        if connection:
            options["processing_connection"] = (connection, "")
        return carried
    try:
        acting = cognitive_parent_context(ctx)
        task = {"task_metadata": _delegating_metadata(acting)}
        role = task_model_role(task, context_fit_plan=getattr(acting, "context_fit_plan", None))
        if role.startswith("fallback:"):
            return _parent_tier(task, role, route, options)
        return str(_inherited_cognition(ctx, settings, route, options).get("processing_preference") or "")
    except Exception:  # an unreadable binding never blocks a start; it only inherits nothing
        import logging

        logging.getLogger(__name__).debug("The work's tier was unreadable for a new helper", exc_info=True)
        return "" if carried is None else None


def cognitive_route_provenance(route: Any) -> str:
    """Only recorded choice facts; model equality never implies a fallback."""
    route = route if isinstance(route, dict) else {}
    chosen = route.get("chosen_by")
    if chosen == "delegator":
        selected = route.get("selected_supervisor_snapshot") or {}
        row = selected.get("selected_subagent_id")
        return f"chosen by the delegator ({row})" if row else "chosen by the delegator"
    if chosen == "parent_fallback":
        return "parent's fallback"
    if chosen == "parent_switch":
        return "parent's own choice"
    if chosen == "inherited":
        followed = str(route.get("follows_role") or "")
        return f"inherited (follows {followed})" if followed else "inherited"
    return ""
