"""Ollama load windows for a model on a given connection and endpoint.

Role windows still cap their own host views. The largest explicitly configured
window on a shared runner (one connection and model) is requested by every role,
avoiding load/cache churn, and is capped by the maximum the model's /api/show
states; a model that states none takes no explicit load (pull it, or use Auto).
No role setting (Auto) means no num_ctx override; /api/ps is the capacity witness.
"""
from __future__ import annotations

import math
from dataclasses import replace
from uuid import uuid4


def load_observation(ps, target):
    """The runner's context and digest, independently. A known empty load has context 0; an unknown size is None."""
    from ouroboros.server_window import _positive, ollama_load

    load = ollama_load(ps, {target["resolved_model"]})
    digest = load.get("digest")
    models = (ps or {}).get("models")
    if not isinstance(models, list) or any(not isinstance(row, dict) or not (row.get("name") or row.get("model"))
                                         for row in models):
        return None, digest
    return (_positive(load.get("context_length")) or None) if load else 0, digest


def fits_load(request, loaded):
    """Use the exact input count or the attempt's density-bound estimate plus its full reply allowance."""
    density = getattr(request.physical_context, "measurement_density", None) or 1.0
    size = request.prompt_tokens_exact or math.ceil(request.prompt_tokens_bounded_estimate * density)
    return size + int(request.max_completion_tokens or 0) <= loaded


def explicit_load_window(requested, maximum):
    """The explicit load the native sender can ask for; Auto sends no override, an unstated maximum cannot size one."""
    if not requested:
        return 0
    return min(requested, maximum) if maximum else None


def ollama_window_advice_facts(target: dict) -> tuple[bool, int | None]:
    """Project passive sizing advice from the captured local /show and any digest already read.

    An explicit cloud tag or a fresh cloud statement excludes local advice. Stale or mismatched
    evidence allows conditional guidance, never a number. This reads no server and changes no record.
    """
    from ouroboros.capability_evidence import _CONFIRMED_TTL_SEC, _age_seconds
    from ouroboros.server_window import ollama_cloud_tag

    record = target.get("ollama_record") or {}
    if record.get("protocol") != "ollama" or ollama_cloud_tag(target.get("resolved_model")):
        return False, None
    digest = target.get("ollama_sizing_digest")
    if ((digest and digest != record.get("digest"))
            or _age_seconds(str(record.get("shown_at") or "")) >= _CONFIRMED_TTL_SEC):
        return True, None
    if record.get("cloud_proxy") is True:
        return False, None
    maximum = record.get("maximum")
    return True, maximum if record.get("local_model") is True and type(maximum) is int and maximum > 0 else None


def native_target_key(target):
    """Only an account-bound physical target may reuse a native protocol or load receipt."""
    from ouroboros.context_window import bound_target_scope
    return "ollama:" + bound_target_scope(target, target.get("requested_model") or target.get("resolved_model", ""))


def thinking_mode_from_show(shown):
    """Only an explicit value domain distinguishes named levels from an on/off switch."""
    capabilities = shown.get("capabilities") if isinstance(shown, dict) else None
    fallback = "legacy" if isinstance(capabilities, list) and "thinking" in capabilities else None
    descriptor = shown.get("thinking") if isinstance(shown, dict) else None
    values = descriptor.get("values") if isinstance(descriptor, dict) else None
    if not isinstance(values, list) or not values or not all(
            isinstance(value, bool) or isinstance(value, str) and value.strip() for value in values):
        return fallback
    # Ollama uses legacy aliases when the advertised descriptor has no valid default.
    default = descriptor.get("default")
    if not isinstance(default, (str, bool)) or default not in values or len(set(values)) != len(values):
        return fallback
    if all(isinstance(value, bool) for value in values) and True in values:
        return "boolean"
    # As on /v1, submit the chosen name and let the model validate it.
    return "named"


def local_chat_model(shown, model):
    """Whether Ollama's ``/api/show`` for ``model`` (the exact requested tag) is about a chat model that runs on this
    server: one with a file of its own (``server_window.ollama_chat_model``, the readiness check's facts: no cloud
    proxy, an architecture, ``completion``), asked by no explicit cloud reference, which Ollama forwards to its cloud
    for ``show`` and ``chat`` alike (its own ``:cloud`` and ``:<tag>-cloud`` tags)."""
    from ouroboros.server_window import ollama_chat_model, ollama_cloud_tag

    return ollama_chat_model(shown) and not ollama_cloud_tag(model)


def _show_capabilities(shown):
    values = shown.get("capabilities") if isinstance(shown, dict) else None
    return values if isinstance(values, list) and all(isinstance(item, str) and item for item in values) else ()


def tools_from_show(shown, model):
    """What Ollama's ``/api/show`` for ``model`` (the exact requested tag) states of tools: ``True`` when its
    ``capabilities`` list ``tools``; ``False`` for a chat model that runs on this server (``local_chat_model``) and
    lists no ``tools``, the one statement a send may withhold its catalogue by (``llm_ollama_wire.payload_for``; Ollama
    itself refuses a request with tools to such a model); ``None`` (unknown) for no list, an empty or malformed one, a
    model without ``completion`` (embeddings), and a model whose chat does not run here."""
    capabilities = _show_capabilities(shown)
    if not capabilities:
        return None
    if "tools" in capabilities:
        return True
    return False if local_chat_model(shown, model) else None


def shown_manifest(shown):
    """The digest of the manifest Ollama's ``/api/show`` says it selected for the requested tag (``manifests``, one row
    ``selected``), ``""`` when it names none: a statement's own identity, never the loaded runner's ``/api/ps`` digest."""
    rows = shown.get("manifests") if isinstance(shown, dict) else None
    picked = [row["digest"] for row in rows if isinstance(row, dict) and row.get("selected") is True
              and isinstance(row.get("digest"), str) and row["digest"]] if isinstance(rows, list) else []
    return picked[0] if len(picked) == 1 else ""


def optional_show_record(record, fresh, shown):
    """A fresh tag read with a maximum and capabilities supplies wire policy even without a manifest digest.

    A partial answer can attest tools and locality without replacing wire policy. An explicit cloud proxy makes
    the old policy inapplicable even if its replacement omits fields. The /ps digest still names the loaded runner.
    """
    if not shown:  # a recognized 404 leaves tools due for another read without erasing the pinned policy
        return {key: value for key, value in record.items() if key not in ("tools", "selected", "tools_at")}
    runtime_fields = ("maximum", "thinking_mode", "template_source")
    remote = any(isinstance(shown.get(key), str) and shown[key].strip() for key in ("remote_host", "remote_model"))
    if remote or (fresh["maximum"] and _show_capabilities(shown)):
        policy = fresh
        if all(record.get(key) == fresh.get(key) for key in runtime_fields):
            policy = {**fresh, "shown_at": record["shown_at"]}
    else:
        policy = record
    return {**policy, **{key: fresh[key] for key in ("tools", "selected", "local_model")}, "tools_at": fresh["shown_at"]}


def saved_native_ollama(target) -> bool:
    """Whether ``target`` is already recorded as a native Ollama server, read without the network."""
    if not isinstance(target, dict) or str(target.get("provider") or "").strip().lower() != "openai-compatible":
        return False
    if isinstance(target.get("ollama_record"), dict) and target["ollama_record"].get("protocol") == "ollama":
        return True
    from ouroboros.server_window import private_host
    if not private_host(target.get("base_url")):
        return False
    from ouroboros import capability_evidence as ce
    key = native_target_key(target)
    if key == "ollama:":
        return False
    record = (ce._read(ce.canonical_evidence_root()).get("native_protocols") or {}).get(key)
    return isinstance(record, dict) and record.get("protocol") == "ollama"


def held_without_tools(target):
    """Whether the route's saved native record states its model takes no tools (``tools_from_show``), read without the
    network: what a fit estimate prices for a call that may go without its catalogue (``loop_routes.priced_schemas``).
    The send itself withholds only by its own fresh ``/api/show`` (``llm_ollama._load_window``)."""
    from ouroboros import capability_evidence as ce

    record = (ce._read(ce.canonical_evidence_root()).get("native_protocols") or {}).get(native_target_key(target))
    return isinstance(record, dict) and record.get("protocol") == "ollama" and record.get("tools") is False


def _window_route(target):
    """Use the capability address captured when this endpoint was resolved, as the planner does."""
    from ouroboros.capability_evidence import route_fingerprint

    identity = target.get("capability_route") or target
    model = identity.get("model") or target.get("requested_model") or target["resolved_model"]
    fp = route_fingerprint(provider=target["provider"], model=model, base_url=identity.get("base_url", ""),
                           headers=target.get("default_headers"))
    return model, fp


def forget_load(data, target):
    """Retire load-dependent statements and outcomes together, preserving the route's sequence."""
    from ouroboros.context_window import bound_target_scope
    held = data.get("probes", {}).pop(native_target_key(target), None)
    scope = bound_target_scope(target, target.get("requested_model") or target["resolved_model"])
    frontier = data.get("main_windows", {}).get(scope)
    if frontier and ("reads" in frontier or "observations" in frontier):
        frontier.pop("reads", None)
        frontier.pop("observations", None)
        return True
    return held is not None


def reply_context_for_current_server(context, target, *, serving_window=None, native=False):
    """Swap stale serving proof for this send's own buffer, only in the reply calculation.

    A native load marker identifies the captured protocol, not the current one. An answered empty native Auto
    read also retires that runner; an unavailable read on an unchanged protocol does not.
    """
    from ouroboros.context_window import WindowLimit, window_authority
    from ouroboros.server_window import PHYSICAL_SOURCES, SOURCE_SERVER_METADATA

    record = context.window_record
    if not record or not record.route_fp or native_target_key(target) != f"ollama:{record.route_fp}":
        return context
    switched = native != (record.load is not None)
    if not switched and not (native and record.load == serving_window == 0):
        return context
    retired = PHYSICAL_SOURCES | {"refusal", "accepted"}
    declared = tuple(limit for limit in record.declared if limit.source not in retired)
    if record.load:  # An explicit plan's total may be clipped to num_ctx or be only the planned num_ctx.
        declared = tuple(limit for limit in declared if limit.kind != "total")
        if record.load_cap:
            declared += (record.load_cap,)
    current = (WindowLimit(serving_window, "total", SOURCE_SERVER_METADATA),) if serving_window else ()
    limits, (floor, _) = window_authority((*declared, *current), record.floor)
    sizing = replace(record, input=limits.get("input"), total=limits.get("total"), floor=floor, declared=declared)
    capacity = sizing.admitted_equivalent if sizing.admitted is not None else None
    return replace(context, window_record=sizing, capacity_total_tokens=capacity)


def load_frontier(target):
    """Snapshot load order and the withdrawn density witness before /api/ps.

    A newer probe can change manual/Auto detail without renumbering the same size.
    """
    from ouroboros import capability_evidence as ce
    from ouroboros.context_window import bound_target_scope, window_read_sequence
    scope = bound_target_scope(target, _window_route(target)[0])
    data = ce._read(ce.canonical_evidence_root())
    record = data.get("main_windows", {}).get(scope) or {}
    order = (window_read_sequence(record) if scope else None, data.get("probes", {}).get(native_target_key(target)),
             record.get("manual_plan"))
    return order, record.get("ollama_density_withdrawn")


def load_detail(requested=0):
    return f"Ollama /api/ps (requested {requested})" if requested else "Ollama /api/ps"


def note_planned_window(target, requested, window):
    """Order an actual manual plan against in-flight /ps reads without redating or renumbering a serving claim.

    Even an empty frontier or a plan agreeing with its current receipt can overtake an unpublished read.
    A conflicting plan also asks the next eligible read to refresh its receipt even at equal size.
    """
    from ouroboros import capability_evidence as ce
    from ouroboros.context_timing import counted
    from ouroboros.context_window import window_read_sequence

    root, key = ce.canonical_evidence_root(), native_target_key(target)
    if not window or key == "ollama:":
        return None
    try:
        with ce._store_transaction(root):
            data = ce._load(root)
            record = data.setdefault("main_windows", {}).setdefault(key.removeprefix("ollama:"), {})
            probes = data["probes"]
            held = probes.get(key) or {}
            record["manual_plan"] = uuid4().hex
            if (held.get("window_tokens") != window and held.get("detail") == load_detail(requested)
                    and held.get("status") == ce.STATUS_CONFIRMED):
                probes[key] = {**held, "reobserve": True}
            counted("evidence_writes", key=("main_windows", key))
            if ce._save(root, data):
                return window_read_sequence(record), str(held.get("window_read_id") or "")
    except OSError:
        pass  # Capability evidence is best effort; the selected size remains usable for planning.
    return None


def planned_window(requested, window, fp, model, provider, observed_at="", baseline=None):
    """A selected num_ctx sizes this plan, not any task using the runner as it is now."""
    from ouroboros import capability_evidence as ce

    return ce.CapabilityEvidence(window or 0, ce.STATUS_ASSERTED if window else ce.STATUS_UNPROBEABLE,
        ce.SOURCE_USER_SETTING if window else ce.SOURCE_NONE, fp, model, provider, ts=observed_at,
        detail="Ollama next-request window", route_facts={"requested_load": requested, "next_load": window or 0,
                "acceptance_can_raise": False, **({"load_baseline": baseline} if baseline is not None else {})})


def plan_statement(data, scope, requested, expected, baseline=None):
    """Use the exact intent's load, not yesterday's load of the same tag when a new plan will request a different size.

    A newer matching /ps supersedes the plan's manifest estimate. Its receipt may change at the same sequence: equal
    buffers do not renumber, but a read under a different intent does not attest this intent (``record_window``).
    """
    from ouroboros import capability_evidence as ce
    from ouroboros.context_window import _frontier_statement, _window_age, window_read_sequence

    stored = data.get("main_windows", {}).get(scope) or {}
    current = _frontier_statement(stored)
    probe = data.get("probes", {}).get("ollama:" + scope) or {}
    order = (window_read_sequence(stored), str(probe.get("window_read_id") or ""))
    if current and requested:
        newer = baseline is not None and (order[0] > baseline[0] or
                    order[0] == baseline[0] and bool(order[1]) and order[1] != baseline[1])
        matching = (probe.get("detail") == load_detail(requested) and probe.get("status") == ce.STATUS_CONFIRMED
                    and current.source == probe.get("source") == ce.SOURCE_SERVER_METADATA
                    and current.tokens == probe.get("window_tokens") <= requested
                    and current.sequence == probe.get("window_sequence") and probe.get("window_sequence_route") == scope
                    and _window_age(str(probe.get("ts") or "")) <= ce._CONFIRMED_TTL_SEC)
        if not matching or expected and current.tokens != expected and not newer:
            current = None
    elif current and str(probe.get("detail", "")).startswith("Ollama /api/show"):
        current = None  # legacy intent was never a load observation
    return current, order, stored.get("observations", ())


def plan_load(data, scope, requested, expected, limits, captured, facts):
    """Rebuild the view from the plan's raw owner cap and one applicable load, or its own next-request size."""
    from ouroboros import capability_evidence as ce
    from ouroboros.context_window import WindowLimit, _PHYSICAL_SOURCES

    baseline = captured.load_baseline if captured else facts.get("load_baseline")
    current, order, observations = plan_statement(data, scope, requested, expected, baseline)
    limits = {kind: limit for kind, limit in limits.items() if limit.source not in _PHYSICAL_SOURCES}
    raw_cap = captured.load_cap if captured else None
    if requested:
        prior = limits.pop("total", None)
        if captured is None and prior is not None:
            cap = facts.get("role_window") or facts.get("ack_window") or (prior.tokens if "next_load" not in facts else 0)
            raw_cap = replace(prior, tokens=cap, acceptance_can_raise=False) if cap else None
        if raw_cap:
            limits["total"] = (replace(raw_cap, tokens=min(raw_cap.tokens, expected))
                               if not current and expected else raw_cap)
        elif not current and expected:
            limits["total"] = WindowLimit(expected, "total", ce.SOURCE_USER_SETTING, acceptance_can_raise=False)
    if current and not limits:
        limits = {current.kind: current}
    rows = [row for row in observations if current and row.get("sequence", 0) > current.sequence]
    return limits, current, rows, baseline if baseline is not None else order, raw_cap


def density_statement_key(record):
    """Only this exact /show statement is withdrawn. New tag reads and wire policy are independent."""
    if record.get("protocol") == "ollama" and record.get("local_model") is True:
        return [record.get(key) for key in ("version", "shown_at", "tools_at", "selected", "digest")]
    return None


def contradicted_density(target, window, digest):
    """A valid /ps can disprove a cached /show even when it cannot state a size."""
    native = target.get("ollama_record") or {}
    if window == 0 or (isinstance(digest, str) and digest.strip() and digest != native.get("digest")):
        return density_statement_key(native)
    return None


def withdraw_density(target, witness):
    """Retire only the contradicted /show, never the window or a subsequent tag read.

    A later load or manual window plan does not restate that /show. Compare its exact witness under
    the evidence lock, independently of the window publisher's sequence and receipt checks.
    """
    from ouroboros import capability_evidence as ce

    key = native_target_key(target)
    if key == "ollama:" or target.get("settings_test"):
        return
    root, scope = ce.canonical_evidence_root(), key.removeprefix("ollama:")
    if (ce._read(root).get("main_windows", {}).get(scope) or {}).get("ollama_density_withdrawn") == witness:
        return
    try:
        with ce._store_transaction(root):
            data = ce._load(root)
            native = data.get("native_protocols", {}).get(key) or {}
            if density_statement_key(native) != witness:
                return
            record = data.setdefault("main_windows", {}).setdefault(scope, {})
            if record.get("ollama_density_withdrawn") != witness:
                record["ollama_density_withdrawn"] = witness
                ce._save(root, data)
    except OSError:
        pass  # Evidence publication is best effort, including after an accepted reply.


def record_window(target, window, *, requested=0, root=None, previous=..., read_sequence=None, replay=False,
                  manual_plan=...):
    """Publish one runner statement and its cached witness together; return its scoped order.

    ``read_sequence``: the scoped order from ``load_frontier`` before the read, or the send's own dispatch order.
    A scope that has moved on since holds a newer statement: this one is not written and has no order.
    A manual plan overtaking the /ps read also prevents publication, without changing the order of a serving claim.
    ``replay``: a read made before a send that finds the scope already saying the same is that statement, and
    takes its order; an answer's closing read never does (it would bind the answer to a load it was not sent under)."""
    if window is None:
        return None
    from ouroboros import capability_evidence as ce
    from ouroboros.context_window import WindowLimit, _put_read, _window_age, bound_target_scope, window_read_sequence
    model, fp = _window_route(target)
    root, key = root or ce.canonical_evidence_root(), native_target_key(target)
    scope = bound_target_scope(target, model)
    if not scope:
        return None
    detail = load_detail(requested)
    try:
        with ce._store_transaction(root):
            data = ce._load(root)
            record = data.setdefault("main_windows", {}).setdefault(scope, {})
            probes = data.setdefault("probes", {})
            held = probes.get(key, {})
            legacy_intent = str(held.get("detail", "")).startswith("Ollama /api/show")
            if manual_plan is not ... and (record.get("manual_plan") != manual_plan or probes.get(key) != previous):
                return None
            if read_sequence is not None and read_sequence != window_read_sequence(record):
                stated = next(iter(record.get("reads", [])), None)
                same = replay and not legacy_intent and (not requested or held.get("detail") == detail) and (
                    stated["tokens"] if stated else 0) == window and (not stated or (
                    stated["kind"], stated["source"], stated.get("instance_id", "")) == ("total", ce.SOURCE_SERVER_METADATA, ""))
                return window_read_sequence(record) if same else None
            if previous is not ... and probes.get(key) != previous:
                # A planner can mark a receipt for re-observation without changing what was witnessed.
                if previous is None or held.get("reobserve") is not True or held != {**previous, "reobserve": True}:
                    return None
            if window == 0:
                # An answered Auto read found no load; an unavailable read never erases one.
                if forget_load(data, target) and not ce._save(root, data):
                    return None
                return window_read_sequence(record)
            if legacy_intent:  # a real read at the same size is not a replay of the old guessed load
                forget_load(data, target)
            if held.get("reobserve") or not (held.get("window_tokens") == window and held.get("detail") == detail
                    and held.get("source") == ce.SOURCE_SERVER_METADATA and held.get("status") == ce.STATUS_CONFIRMED
                    and _window_age(str(held.get("ts") or "")) < ce._CONFIRMED_TTL_SEC / 2):
                evidence = ce.CapabilityEvidence(window, ce.STATUS_CONFIRMED, ce.SOURCE_SERVER_METADATA, fp, model,
                                                 target["provider"], ts=ce.utc_now_iso(), detail=detail)
                held = ce.stamp_receipt(evidence).to_json()
            limit, changed = _put_read(record, WindowLimit(window, "total", ce.SOURCE_SERVER_METADATA,
                                      held["ts"], read_id=held.get("window_read_id", "")), scope)
            probe = {**held, "window_sequence": limit.sequence, "window_sequence_route": scope}
            if changed or probes.get(key) != probe:
                ce._drop_expired_probes(data)
                probes[key] = probe
                if not ce._save(root, data):
                    return None
            return limit.sequence
    except OSError:
        return None  # publication is best effort; the request's own refusal remains useful


def settled_load(target, requested, window, before, observed, order):
    """Bind a reply to the witnessed load. Before dispatch only /api/ps teaches; requesting a new num_ctx is no
    evidence of a load. A closing read can bind a changed explicit load only if it matches the request and no other
    writer overtook its dispatch statement. Preserve the requested setting before the model's cap: the planner
    uses it to distinguish manual from Auto evidence. Auto binds a changed load only if it went out cold."""
    if requested:
        if window == before:
            return observed, order if observed in (None, window) else None
        if order is None or observed != window:
            return observed, None
        closing_order, previous, manual_plan = target["ollama_closing_frontier"]
        opening = target["ollama_load_frontier"][1]
        # A plan before the closing read can ask it to renew the same receipt. A different receipt cannot
        # be adopted here: it would let the reply overwrite a statement it never went out under.
        if closing_order != order or not (
                previous == opening or opening is not None and previous == {**opening, "reobserve": True}):
            return observed, None
        return observed, record_window(target, window, requested=requested, read_sequence=order,
                                       previous=previous, manual_plan=manual_plan)
    if order is not None and observed is not None and observed != before:
        current = record_window(target, observed, read_sequence=order)
        return (observed, current) if not before and current is not None else (before, order)
    return observed, order


def load_statement(target, sequence):
    """A JSON-stable binding on every native answer. No sequence means an unpublished or unwitnessed load and
    cannot teach capacity. Unlike an ordinary provider's absent statement, it never writes unconditionally
    (``context_anchor.record_input_anchor``)."""
    return [native_target_key(target).removeprefix("ollama:"), sequence]


def stamp_refusal_load(error, target, requested, window, previous_load, loaded, sequence):
    loaded, sequence = settled_load(target, requested, window, previous_load, loaded, sequence)
    if loaded is None and (not window or previous_load == window):
        loaded = previous_load
    error.nominal_context_window = min(loaded or 0, window or loaded or 0)
    error.ollama_load_statement = tuple(load_statement(target, sequence))
    error.route_caution, error.route_caution_key = target.get("tools_refused") or (None, "")  # ``payload_for``


def completed_load(response, payload, window, statement):
    """A late answer from an old load is paid usage, never evidence for the current runner."""
    response["usage"]["ollama_context"] = {
        "requested": payload["options"].get("num_ctx"), "loaded": window or None,
        "read": "answered" if window is not None else "unavailable"}
    response["usage"]["ollama_load_statement"] = statement
    # The native guard refuses overflow. Usage counts the rendered template;
    # a character estimate cannot establish which words were consumed.
    actual = response["usage"]["prompt_tokens"]
    bounded = min((n for n in (window, payload["options"].get("num_ctx")) if n), default=0)
    response["usage"]["capacity_input_tokens"] = min(actual, bounded)
    excess = response["usage"]["total_tokens"] - bounded
    if bounded and excess > 0:
        response["usage"]["ollama_context"]["exceeded_by"] = excess
    return response
