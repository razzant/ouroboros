"""Passive context evidence for inspect_route. No live catalogs, serving checks or current prompt."""
from __future__ import annotations

from dataclasses import asdict, replace
from functools import partial
from types import SimpleNamespace

from ouroboros import capability_evidence as ce, response_limits
from ouroboros.context_window import native_load_window_binding, resolve_window, route_observation_scope
from ouroboros.provider_models import parse_claudexor_model, parse_model_route, subscription_binding_mismatch


RECORDED_CATALOG = "recorded OpenRouter catalog"


def _acting_role(ctx):
    from ouroboros.lead_fact import attempt_source
    from ouroboros.model_slots import acting_model_role, task_model_role

    # A held send names its own chooser. The work's policy can stay another one.
    fallback = attempt_source(getattr(ctx, "route_choice", None)) == "fallback"
    return (getattr(ctx, "active_role_override", None) or getattr(ctx, "_switch_role", None)
            or (fallback and getattr(ctx, "_lead_role", None)) or acting_model_role(ctx)
            or task_model_role({"task_metadata": getattr(ctx, "task_metadata", {})}))


def _exclusions_preview(ctx):
    """What the work's kept account exclusions say. Reading them can reconcile outstanding waits, so a copy answers."""
    from ouroboros.compatible_profiles import isolate_preview_exclusions

    preview = SimpleNamespace(task_metadata=getattr(ctx, "task_metadata", {}), model_wait_context=SimpleNamespace())
    isolate_preview_exclusions(preview, ctx, {})
    return preview


def _options(ctx, model, role, settings, subagent):
    pin = None
    if subagent:
        route = subagent["configured"]["route"]
        pin = "" if "row_account" in subagent.get("start", {}) else route.get("credential_profile_id", "")
    elif ctx is not None:
        from ouroboros.lead_fact import named_route_binding
        from ouroboros.llm_attempt import ConnectionUnavailable
        from ouroboros.route_choice import live_route_scope

        overrides = getattr(getattr(ctx, "model_wait_context", None), "overrides", None) or {}
        with live_route_scope(read_only_settings=settings):
            name, local, pin = named_route_binding(model, False, role, overrides=overrides,
                                                   tool_ctx=_exclusions_preview(ctx))
        # A wait card's account, or its Auto, holds for any model of the same subscription and engine.
        if pin is None or local or name != model and subscription_binding_mismatch(
                parse_model_route(model, use_local=False), parse_model_route(name, use_local=False)):
            raise ConnectionUnavailable(model, "account_pin_binding_unconfirmed")
    return ce.model_account_options(model, role=role, settings=settings, credential_profile_id=pin)


def _catalog_rows(data):
    yield from data.get("probes", {}).items()
    # Saving a confirmation reads the catalog too, but keeps that read only with the confirmation.
    for fp, ack in data.get("owner_acks", {}).items():
        if isinstance(ack, dict) and ack.get("route_fp") == fp:
            row = ack.get("binding_evidence")
            if isinstance(row, dict) and row.get("account_fingerprint") and row.get("provenance"):
                yield fp, row


def _selector(model):
    # A send reads a literal `` (local)`` as part of the id on these network routes.
    return (parse_model_route(model, use_local=False).connection, *parse_claudexor_model(model))


def _catalog(data, requests):
    """One pass for the inspected subscriptions. Keep only their selectors and the latest sightings of their pins."""
    from ouroboros.claudexor_model_source import SOURCE_ID

    now, latest, matches, auto = ce.utc_now(), {}, {}, set()
    for model, pin in requests:
        engine, source, _ = key = _selector(model)
        matches[key] = {}
        if pin:
            latest[engine, source, pin] = (None, set())
        else:
            auto.add(key)
    for fp, row in _catalog_rows(data):
        if not isinstance(row, dict) or row.get("provider") != "claudexor" or row.get("route_fp") != fp:
            continue
        saved = str(row.get("model") or "")
        try:
            engine, source, _ = key = _selector(saved)
        except ValueError:
            continue
        if key not in auto and not latest:
            continue
        seen = ce._observation(row)
        # Only Claude Code confirms a window without an account, from a dated reply on this sign-in.
        if (not seen and source == SOURCE_ID and row.get("account_fingerprint") == "" and row.get("provenance")
                and row.get("status") == ce.STATUS_CONFIRMED and row.get("source") == ce.SOURCE_PROVIDER_METADATA
                and response_limits.positive_limit(row.get("window_tokens"))):
            seen = {**row, "observed_at": row.get("ts")}
        if not seen or seen.get("source_id") != source or not seen.get("credential_profile_id"):
            continue
        profile = engine, source, seen["credential_profile_id"]
        if profile not in latest and key not in auto:
            continue
        binding = {k: seen[k] for k in ce._ACCOUNT_BINDING_FIELDS}
        if ce.route_fingerprint(provider="claudexor", model=saved, options=binding) != fp:
            continue
        if any(row.get(k) and row[k] != v for k, v in binding.items()):
            continue
        stamp = ce.parse_deadline_ts(seen["observed_at"])
        if stamp is None or stamp > now:
            continue
        if profile in latest:
            last, identities = latest[profile]
            if last is None or stamp > last:
                latest[profile] = stamp, {binding["account_fingerprint"]}
            elif stamp == last:
                identities.add(binding["account_fingerprint"])
        if key in matches:
            rows = matches[key]
            if fp in rows:
                row = ce._merge_catalog_probe(rows[fp][2], row)
            rows[fp] = (saved, binding, row)
    return latest, matches


def _accounts(catalog, model, options):
    """An account can be seen on another selector. Its numbers belong only to their exact route."""
    latest, matches = catalog
    engine, source, _ = key = _selector(model)
    found, current = matches[key].values(), None
    if pin := options["credential_profile_id"]:
        stamp, identities = latest[engine, source, pin]
        if len(identities) != 1:
            return [], [], None
        identity, = identities
        binding = dict(options, account_fingerprint=identity)
        found = [item for item in found if item[1] == binding]
        if identity and (ce.utc_now() - stamp).total_seconds() <= ce._CONFIRMED_TTL_SEC:
            current = binding
    return [item for item in found if item[0] == model], [item for item in found if item[0] != model], current


def _dated(tokens, stamp):
    if not response_limits.positive_limit(tokens):
        raise ValueError("Invalid token count")
    parsed = ce.parse_deadline_ts(stamp)
    age = ce._age_seconds(stamp)
    return {"tokens": tokens, "observed_at": parsed.isoformat() if parsed else None,
            "age_seconds": int(age) if age != float("inf") else None}


def _refusal_basis(basis):
    return basis if basis in {"anchored_estimate", "provider_stated", "exact_local_count"} else "unrecorded"


def _plan_load(plan):
    # A load read after the plan was made can correct the size the plan expected.
    return {**native_load_window_binding(plan),
            "baseline": getattr(getattr(plan, "window_record", None), "load_baseline", None)}


def _kept_load(ctx):
    """The Ollama size and role window this work carries on with: what ``owner_wait.continuation_state`` would save."""
    from ouroboros.model_slots import acting_model_role

    plan = getattr(ctx, "context_fit_plan", None)
    if (getattr(plan, "model", None) == getattr(ctx, "active_model", None)
            and getattr(plan, "model_role", None) == acting_model_role(ctx)):
        return _plan_load(plan)
    return getattr(ctx, "_restored_native_load_window", None) or {}


def _return_view(ctx, primary, settings, mode, model, use_local, role):
    """The load and context mode a Return resumes. The loop's own rule decides on a copy, so nothing held is released."""
    from ouroboros.primary_route_observation import held_primary_view
    from ouroboros.route_choice import live_route_scope

    plan = getattr(ctx, "context_fit_plan", None)
    if plan is None:
        return {}, mode
    copy = SimpleNamespace(**{key: getattr(ctx, key, None) for key in (
        "active_model", "active_use_local", "_primary_view")}, primary_route=primary)
    with live_route_scope(read_only_settings=settings):
        plan, mode = held_primary_view(copy, plan, mode, model=model, use_local=use_local, role=role)
    return _plan_load(plan), mode


def _native_load(data, target, scope, settings, role, kept):
    """What the next request asks an Ollama server to load, beside the model's own dated maximum."""
    from ouroboros.server_window import bind_native_load, private_host

    saved = data.get("native_protocols", {}).get("ollama:" + scope, {}) if scope else {}
    if saved.get("protocol") != "ollama" or not private_host(target.get("base_url")):
        return None
    route = dict(provider="openai-compatible", window_observation_fp=scope, _resolved_target=dict(target))
    bind_native_load(route, kept, settings, role)
    load, cap = route["_resolved_target"]["bound_load_window"], route.get("bound_role_window")
    maximum, shown_at = response_limits.positive_limit(saved.get("maximum")), saved.get("shown_at", "")
    fresh = ce._age_seconds(shown_at) <= ce._CONFIRMED_TTL_SEC
    return SimpleNamespace(load=load, cap=cap, baseline=kept.get("baseline") if cap is not None else None,
                           maximum=maximum, shown_at=shown_at, fresh=fresh, expected=min(load, maximum if fresh else 0))


def _native_view(native, facts):
    view = {"requested_tokens": native.load or None, "requested_by": "settings" if native.cap is None else "this_work"}
    if native.cap is not None:
        view["kept_role_window_tokens"] = native.cap or None
    view["model_maximum"] = (dict(_dated(native.maximum, native.shown_at), stale=not native.fresh)
                             if native.maximum else None)
    if "requested_load" in facts:
        view["condition"] = (
            "No saved load matches this request. The real size is known only after Ollama loads the model.")
    return view


def _origin(limit, facts, native):
    """Who set a limit. An owner's number cut to the next Ollama load still carries the owner's name and date."""
    size, owned = facts.get("next_load") if native else 0, facts.get("role_window") or facts.get("ack_window") or 0
    if not size or limit.tokens != size or 0 < owned <= size:
        return limit, None
    if size < native.load:
        return replace(limit, source=ce.SOURCE_SERVER_METADATA, observed_at=native.shown_at), "model_maximum"
    return replace(limit, source=ce.SOURCE_USER_SETTING, observed_at=""), "requested_load"


def _recorded_catalog(route, row):
    """OpenRouter's recorded catalog as a probe row, where the next plan would size by it instead of ``row``.

    It lists native ids, so every spelling of a route finds its model. An old catalog keeps its date and sets no limit.
    """
    from ouroboros.llm_capability_policy import recorded_openrouter_catalog

    if row and not row.get("stale") and ce._probe_age(row) <= ce._CONFIRMED_TTL_SEC:
        return None
    models, observed = recorded_openrouter_catalog()
    stated = models.get(parse_model_route(route["model"], use_local=False).model, {}).get("context_length")
    if not response_limits.positive_limit(stated) or ce._age_seconds(observed) >= (
            ce._probe_age(row) if row else float("inf")):
        return None
    return dict(window_tokens=stated, status=ce.STATUS_CONFIRMED, source=ce.SOURCE_PROVIDER_METADATA, ts=observed,
                stale=ce._age_seconds(observed) > ce._CONFIRMED_TTL_SEC)


def _saved(route, target, scope, data, native, catalog):
    """Same keys as the window reader. A local instance would need a live health check."""
    from ouroboros import kimi_code
    from ouroboros.server_window import private_host

    provider, model = route["provider"], route["model"]
    if kimi_code.is_kimi_profile(target):
        route["base_url"] = target["base_url"]
    elif provider == "openai-compatible" and private_host(route["base_url"]):
        route["headers"] = target.get("default_headers")
    fp = ce.route_fingerprint(**route)
    key = kimi_code.metadata_cache_key(fp, target, model)
    if native:
        from ouroboros.llm_ollama_policy import plan_statement, planned_window

        key = "ollama:" + scope
        if not plan_statement(data, scope, native.load, native.expected, native.baseline)[0]:
            return planned_window(native.load, native.expected, fp, model, provider, baseline=native.baseline)
    row = (catalog if provider == "claudexor" else data.get("probes", {}).get(key)) or {}
    evidence = ce.CapabilityEvidence(0, ce.STATUS_UNPROBEABLE, ce.SOURCE_NONE, fp, model, provider, **route["options"])
    usable = (provider != "local" and row.get("route_fp") == fp and row.get("provider") == provider
            and row.get("model") == model and row.get("status") == ce.STATUS_CONFIRMED
            and row.get("source") in {ce.SOURCE_PROVIDER_METADATA, ce.SOURCE_SERVER_METADATA}
            and row.get("window_kind", "total") in {"total", "input"}
            and response_limits.positive_limit(row.get("window_tokens"))
            and (not key.startswith("ollama:") or str(row.get("detail", "")).startswith("Ollama /api/ps"))
            and all(row.get(k) == v for k, v in route["options"].items()))
    listed = (_recorded_catalog(route, row if usable else None)
              if ce._uses_public_router_metadata(provider, model, route["base_url"]) else None)
    if listed:
        evidence = ce._cached_evidence(listed, fp, model, provider, stale=listed["stale"], detail=RECORDED_CATALOG)
    elif usable:
        stale = row.get("stale") or ce._probe_age(row) > ce._CONFIRMED_TTL_SEC
        evidence = ce._cached_evidence(row, fp, model, provider, stale=bool(stale))
        if provider == "claudexor" and not scope and not stale:
            # This reply's own output maximum can size its example. No statistics belong to a sign-in alone.
            reply = row.get("response_limit") or {}
            if not reply.get("stale") and reply.get("route_fp") == fp and reply.get("observed_at") == evidence.ts:
                evidence.response_limit = {"max_output_tokens": response_limits.positive_limit(reply.get("max_output_tokens"))}
    ce.keep_server_window(evidence)
    return evidence


def _view(model, options, catalog=None, *, provider, role, settings, pin, mode, target, root, data, kept):
    from ouroboros.context_budget import context_mode_limits

    local = provider == "local"
    base = (target.get("capability_route") or {}).get("base_url", "")
    route = dict(provider=provider, model=model, base_url=base, options=options)
    scope = route_observation_scope(dict(route, use_local=local), settings, target=target or None)
    native = _native_load(data, target, scope, settings, role, kept) if provider == "openai-compatible" else None
    evidence = _saved(route, target, scope, data, native, catalog)
    reported = None
    if ce.is_known(evidence) and evidence.source != ce.SOURCE_USER_SETTING:
        reported = dict(_dated(evidence.window_tokens, evidence.ts), source=evidence.source,
                        kind=evidence.window_kind, stale=evidence.stale)
        if provider == "claudexor" and not scope:
            reported["from_reply"] = True
        if evidence.detail == RECORDED_CATALOG:
            reported["from_catalog"] = True
    sized = ce.apply_window_ack(evidence, route, data)
    # The number as confirmed, also where a role window or the next load decides instead.
    ack = (_dated(sized.route_facts.get("ack_window") or sized.window_tokens, sized.ts)
           if sized.source == ce.SOURCE_OWNER_ACK else None)
    if not local and (provider != "claudexor" or scope):
        sized.response_limit = asdict(response_limits.probe_response_limit(
            root, sized, route, target=target, snapshot=data))
    sized, inherited = response_limits.resolve_role_window(
        sized, model=model, role=role, use_local=local, settings=settings, account_pin=pin,
        window=native.cap if native else None)
    reserve = response_limits.preview_reserve(sized, role, use_local=local, serving_window=0)
    if role not in {"light", "deep_review"}:
        reserve = context_mode_limits(mode, mode, reserve,
                                      working_reserve_tokens=sized.route_facts.get("working_reserve_tokens"))[1]
    record = resolve_window(sized, reserve, root=root, bound=bool(scope), observation_fp=scope,
                            snapshot=data, publish=False, load=native.load if native else None)
    view = {"reported_window": reported, "reserve_tokens": record.reserve,
            "start_input_tokens": record.usable, "under_way_input_tokens": record.admitted,
            "under_way_charge_tokens": record.input_bound(under_way=True)[2] if record.limiting else None,
            "largest_accepted_input": _dated(record.accepted, record.accepted_at) if record.accepted else None,
            "limits": {}, "recent_refusal": None}
    if inherited and inherited["limited_by_account"]:
        view["inheritance_limited_by_account"] = True
    for limit in (record.total, record.input):
        if limit:
            limit, basis = _origin(limit, sized.route_facts, native)
            if limit.source == "refusal":
                basis = _refusal_basis(limit.basis)
            elif limit.source == "accepted":
                basis = "Past input only. Actual capacity unknown."
            view["limits"][limit.kind] = dict(_dated(limit.tokens, limit.observed_at), source=limit.source,
                                              **({"basis": basis} if basis else {}))
    if native:
        view["native_load"] = _native_view(native, sized.route_facts)
    if ack:
        view["owner_ack"] = ack
    # Even a refusal above a smaller owner limit can change the charge against a total. Only this field
    # can date that one, so it goes before a newer refusal that ``limits`` already dates.
    unlisted = record.floor is None and view["limits"].get("total", {}).get("source") != "refusal"
    rows = data.get("main_windows", {}).get(scope, {}).get("observations", []) if scope else []
    for row in reversed(rows):
        if not row.get("refused") or ce._age_seconds(row["ts"]) > ce._CONFIRMED_TTL_SEC:
            continue
        limit = view["limits"].get(row["kind"])
        if not limit or (row["kind"] != "total" if unlisted else limit["source"] != "refusal"):
            continue
        view["recent_refusal"] = dict(_dated(row["refused"], row["ts"]), kind=row["kind"],
                                      basis=_refusal_basis(row.get("basis")))
        break
    return view


_SHOWN = {
    "reported_window": lambda v: (not v["stale"], v["observed_at"]),
    "largest_accepted_input": lambda v: (v["tokens"], v["observed_at"]),
    "recent_refusal": lambda v: v["observed_at"],
    "owner_ack": lambda v: v["observed_at"],
}
_CHOSEN_BY = "newest reported window, largest accepted input, newest limiting refusal, newest confirmation"


def _examples(views):
    """At most four anonymous examples and how they were chosen.

    Each keeps its own calculation, with the refusal that changed it. ``shows`` names what it was chosen for.
    """
    selected = {}
    for field, key in _SHOWN.items():
        candidates = (v for v in views if v.get(field) and v[field]["age_seconds"] is not None)
        winner = max(candidates, key=lambda v: key(v[field]), default=None)
        if winner:
            selected.setdefault(id(winner), winner).setdefault("shows", []).append(field)
    for view in selected.values():
        if "largest_accepted_input" not in view["shows"]:
            del view["largest_accepted_input"]
        if not view["recent_refusal"]:
            del view["recent_refusal"]
    known = sum(any(view.get(field) for field in _SHOWN) for view in views)
    return {"examples": list(selected.values()), **({"examples_selection": {
        "sign_ins_with_evidence": known, "shown": len(selected), "chosen_by": _CHOSEN_BY}} if known else {})}


def _history(rows, project):
    """The other spelling's dated facts alone. Its allowances would read as this route's."""
    found = _examples([dict(project(*row), recorded_under=row[0]) for row in rows])
    return {**found, "examples": [{key: view[key] for key in ("recorded_under", "shows", *view["shows"])}
                                  for view in found["examples"]]}


def _role_name(role):
    from ouroboros.model_slots import MODEL_ROLE_SETTINGS

    return role if role in MODEL_ROLE_SETTINGS or role == "lead" or (
        role.startswith("fallback:") and role[9:].isdigit()) else "subagent"


def _prepare(view, model, provider, target, role, *, owner, subagent, settings, mode, kept, root, data, subscriptions):
    """Fill one view, deferring subscriptions until both pins are known."""
    from ouroboros.llm_attempt import ConnectionUnavailable

    if role in {"vision", "websearch", "safety"}:
        view["reserve_basis"] = "Main loop illustration. Individual helper calls set their own allowance."
    if provider == "local":
        view["reserve_basis"] = "Local fallback allowance without a live buffer or output check."
    try:
        options = _options(owner, model, role, settings, subagent) if provider == "claudexor" else {}
        window, author, _ = response_limits.role_window_declaration(
            model, role, use_local=provider == "local", settings=settings)
        view["role_window"] = {"tokens": window, "from_role": author} if window else None
    except ConnectionUnavailable:
        view.update(account="incompatible", reason="The subscription pin does not apply to this route.")
        return
    if not target and provider not in {"local", "claudexor"}:
        view["reason"] = "Connection unresolved"
        return
    pin = options.get("credential_profile_id")
    project = partial(_view, provider=provider, role=role, settings=settings, pin=pin,
                      mode=mode, target=target, root=root, data=data, kept=kept)
    if provider == "claudexor":
        view.update(account="pinned" if pin else "auto", live_model_version=None)
        subscriptions.append((view, model, options, project))
    else:
        view.update(project(model, options))


def _subscription(catalog, model, options, project):
    accounts, renamed, current = _accounts(catalog, model, options)
    if current and accounts:
        return dict(project(*accounts[0]), account_scope=(
            "Last recorded window binding for the pinned profile. Its current sign-in is not checked."))
    scope = ("Next account unknown." if not options["credential_profile_id"] else "Pinned login unverified." if not current
             else "No catalog entry for this route on the pin's last recorded sign-in.")
    examples = _examples([project(*account) for account in accounts])
    if renamed and not examples["examples"]:
        scope += " Examples were saved under another name of this route and set no limit here."
        examples = _history(renamed, project)
    elif examples["examples"]:
        scope += " Each example uses one past sign-in on this engine and model selector."
    # A catalog probe can expire before this model's observations. Only the login crosses selectors.
    return dict(project(model, current or options), account_scope=scope, **examples)


def _retry_target(ctx, model, provider, role, mode, settings, prepare):
    """Where Return and Wait would send this work now, when that is not the acting route.

    A wait card's choice, a later save of the role the work follows and the load kept for the primary count here.
    """
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.llm_routing import resolve_target
    from ouroboros.owner_model import current_primary, primary_target

    if not (getattr(ctx, "primary_route", None) or {}).get("model"):
        return None
    here = (model, provider == "local", role)
    primary = current_primary(ctx, settings)
    waiter = getattr(ctx, "model_wait_context", None)
    for route in (ctx.primary_route, primary):  # On its primary a work has nothing to return to, even after a save.
        name, use_local, home = primary_target(SimpleNamespace(primary_route=route, model_wait_context=waiter))
        parsed = parse_model_route(name, use_local=use_local)
        if (parsed.model if use_local else name, use_local, home) == here:
            return None
    target = {}
    if not use_local:
        try:
            target = resolve_target(name)
        except (ValueError, ConnectionUnavailable):
            pass  # The view names the connection as unresolved.
    kept, mode = _return_view(ctx, primary, settings, mode, name, use_local, home)
    view = {"model": name, "use_local": use_local, "role": _role_name(home), "context_mode": mode}
    prepare(view, parsed.model if use_local else name, parsed.kind, target, home, mode=mode, kept=kept)
    return view


def inspect_window(model, provider, target, *, ctx, role, named, subagent):
    """The inspected role, the latest saved claims and the two input allowances for that role."""
    from ouroboros import config, route_choice
    from ouroboros.server_runtime import apply_runtime_provider_defaults

    if subagent:
        check, role = "subagent_model", "subagent"
    elif role:
        check = "route_for_role" if named else "configured_role"
    elif named:
        check, role = "new_primary", route_choice.LEAD_ROLE
    else:
        check, role = "acting", _acting_role(ctx)
    settings, _, _ = apply_runtime_provider_defaults(config.runtime_settings())
    mode = config.normalize_context_mode(getattr(ctx, "active_context_mode", "") or config.get_context_mode())
    result = {"inspection": check, "role": _role_name(role),
              "context_mode": mode,
              "scope": "Accepted input is one past model request on this binding. Usage totals can combine requests.",
              "on_switch": "The host remeasures the request and may shorten visible history. It can still be refused."}
    if check == "new_primary":
        result["assumption"] = "New primary. A temporary switch may keep the current role's account and window."
    root, acting = ce.canonical_evidence_root(), check == "acting"
    data, subscriptions = ce._read(root), []
    prepare = partial(_prepare, owner=ctx if acting else None, subagent=subagent, settings=settings,
                      root=root, data=data, subscriptions=subscriptions)
    prepare(result, model, provider, target, role, mode=mode, kept=_kept_load(ctx) if acting else {})
    if acting and (back := _retry_target(ctx, model, provider, role, mode, settings, prepare)):
        result["retry_target"] = back
    if subscriptions:
        catalog = _catalog(data, [(name, opts["credential_profile_id"]) for _, name, opts, _ in subscriptions])
        for view, name, options, project in subscriptions:
            view.update(_subscription(catalog, name, options, project))
    return result
