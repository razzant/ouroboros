"""Estimate the total window after a measured start refusal, against the same captured work.

A trial is advice, not a route change, new source capture or send. It prices the ordinary
start and its first request separately: each chooses a density at a different raw size.
"""
from __future__ import annotations

import math
from copy import copy
from dataclasses import asdict, replace
from functools import cache

from ouroboros.context_measurement import (
    MinimumViewUnfit, UncapturedStartToolShape, _request_rows, captured_schema_reference,
    captured_tool_frames, estimate_context_prompt_tokens, main_context_profile, own_count, start_density,
)
from ouroboros.context_window import WindowLimit, resolve_window, statement_key

_ROUNDING = 1_000  # one display unit of spare room, not an estimate or a bound of the unseen live suffix


def _rounded(tokens: int) -> int:
    return -(-tokens // _ROUNDING) * _ROUNDING


def _start_tail(task, env, registry):
    """Known first-round rows, the full optional opening Reply, and the late clock's estimated weight."""
    from ouroboros.capability_breakage import preview_start_messages
    from ouroboros.chat_references import reply_target
    from ouroboros.dialogue_provenance import excerpt_citation
    from ouroboros.reply_source import owner_opening, reply_source_text
    from ouroboros.send_clock import pending_clock_row_tokens
    from ouroboros.tool_policy import routine_capability_omissions

    omissions = routine_capability_omissions(getattr(registry, "capability_omissions", tuple)())
    ctx = getattr(registry, "_ctx", None)
    rows, reply = preview_start_messages(ctx, omissions), []
    meta = getattr(ctx, "task_metadata", None) or task.get("task_metadata") or task.get("metadata") or task
    if owner_opening(ctx, meta) and (reference := meta.get("reply_reference")):
        root = task.get("budget_drive_root") or getattr(ctx, "budget_drive_root", None) or env.drive_root
        target = reply_target(root, reference, with_source=True, visible=True)
        if target.get("address") and not target.get("program_source"):
            if not target.get("source_available"):
                return None  # do not price an unread source as no bytes
            reply = [{"role": "user", "content": text} for text in
                     (reply_source_text(target), excerpt_citation(target)) if text]
    return rows, reply, pending_clock_row_tokens(meta, task_type=task.get("type", ""))


def _observed_local_price(forms, serving, wire):
    view = getattr(forms, "exact_view", None)
    observed = getattr(forms, "exact_view_evidence", None) or {}
    if view and view[1] and serving and serving.instance_id and (observed.get("instance"), observed.get("window")) == (
            serving.instance_id, serving.tokens):
        return view[1], estimate_context_prompt_tokens(view[0], observed["schemas"], **wire)
    return 0, 0


def _reply_ceiling(output, record, serving, *, mode="", basis="", provider=""):
    """Highest possible reply before fitting the input; the search bound allows any reachable mode or density.
    The built-in and subscription engines keep their own reply contracts."""
    from ouroboros.context_budget import NATIVE_REPLY_PROVIDERS, main_reply_ceiling, main_reply_may_grow
    from ouroboros.llm_local import local_context_limits

    maximum = record.output
    proof = maximum.tokens if maximum and maximum.source != "legacy_owner_ceiling" and main_reply_may_grow(
        required_book_tokens=0, hinted_start=False, measurement_basis=basis, nano=mode == "nano") else 0
    ceiling = main_reply_ceiling(output, proof, record.total is not None,
                                 owner=provider not in NATIVE_REPLY_PROVIDERS and maximum is not None and maximum.source == "owner_ack")
    return max(output, local_context_limits(ceiling, _buffer(serving))[1]) if serving else ceiling


def _first_request(trial, forms, view, tools_for, wire, counted, density_at, edges, tail, native, serving):
    """Worst admission comparison over the possible schema shapes and reachable density bands."""
    from ouroboros.context_budget import RECLAIM_LOW_WATER_DIVISOR, context_mode_limits, reply_allowance_tokens
    from ouroboros.llm_attempt import main_context_fit_refusal, main_context_response_reserve
    from ouroboros.usage_accounting import AttemptRequest, PhysicalAttemptContext

    contents, mode = view
    system, _, data = contents[mode]
    tools, notices = tools_for(mode)
    core = forms.core
    rows = _request_rows(system, core.user_content_json, core.supplementary_messages_json, room_data=data)
    fixed, reply_rows, clock_tokens = tail
    rows.extend([*notices, *fixed])
    exact, exact_raw = counted
    local_ratio = exact / exact_raw if exact_raw else 0.0
    reserve = context_mode_limits(mode, forms.preferred, trial.output_reserve,
                                  working_reserve_tokens=trial.working_reserve)[1]
    # A proposed Ollama load is not a /ps observation, but its num_ctx must hold the whole native reply.
    record = replace(trial.window_record, reserve=reserve, floor=None if native is not None else trial.window_record.floor)
    admitted = record.admitted_equivalent
    reply_window = serving or admitted
    separate_buffer = reply_window != admitted
    worst = (0, None)
    # Native Ollama can omit the schema envelope on a last route. A smaller raw request can cost more: it need
    # not select the same density witness. The actual sender still decides whether it may send tools.
    for schemas in (tools, []) if native is not None and tools else (tools,):
        # The lower edge is one pre-clock envelope: separately rounding its host rows can skip a witness band.
        lower = estimate_context_prompt_tokens(rows, schemas, **wire)
        upper = (estimate_context_prompt_tokens(rows + reply_rows, schemas, **wire) if reply_rows else lower) + _ROUNDING
        sizes = {lower, upper, *(edge for edge in edges if lower < edge < upper)}
        if separate_buffer:
            # Raw input bounds the reply from above. Within one density band, charged input plus the
            # clamped reply can peak where the reply first leaves its ceiling, not just at the ends.
            slack = -(-reply_window // RECLAIM_LOW_WATER_DIVISOR)
            knees = {reply_window - slack - _reply_ceiling(trial.output_reserve, record, serving, mode=mode,
                     basis=density_at(size)[1], provider=trial.route["provider"]) for size in sizes}
            sizes.update(knee for knee in knees if lower < knee < upper)
        for size in sorted(sizes):
            ratio, basis = density_at(size)
            if serving and basis == "cold_estimate" and not local_ratio:
                raise UncapturedStartToolShape("no comparable local request price")
            # The sender keeps the pre-clock density and admits the stamped candidate. Use the earlier, smaller
            # input for the reply's upper bound too: the actual stamp can only reduce room for its reply.
            charged = max(ratio, local_ratio)
            needed = max(exact, math.ceil(size * charged))
            ceiling = _reply_ceiling(trial.output_reserve, record, serving, mode=mode, basis=basis,
                                     provider=trial.route["provider"])
            reply = reply_allowance_tokens(caller_max_tokens=ceiling, nano=mode == "nano", owner_nano=forms.preferred == "nano",
                input_tokens=size if separate_buffer else needed, raw_input_tokens=size,
                window_record=None if separate_buffer else record, window_tokens=reply_window,
                cold_estimate=not separate_buffer and basis == "cold_estimate")
            physical = PhysicalAttemptContext(main_context_profile(trial, mode), mode, basis, record.route_fp, "1", None,
                admitted, False, False, response_reserve_tokens=reserve, window_record=record)
            request = AttemptRequest(trial.route["model"], trial.route["provider"], physical_context=physical,
                                     candidate_measurement_kind="canonical_json_v1", max_completion_tokens=reply,
                                     prompt_tokens_bounded_estimate=max(needed, math.ceil((size + clock_tokens) * charged)))
            if refused := main_context_fit_refusal(request):
                binding = record.input_bound(main_context_response_reserve(request), under_way=True)[1]
                worst = max(worst, (-int(refused["free_tokens"]), binding), key=lambda item: item[0])
    return worst


def _buffer(window):
    return {"confirmed": True, "context_window": window}


def _window_edit(state, snapshot, record):
    """Empty setting means a size estimate only, not a Main edit. A role cap is distinct from the serving buffer."""
    from ouroboros import capability_evidence as ce
    from ouroboros.llm_ollama_policy import native_target_key, ollama_window_advice_facts
    from ouroboros.route_choice import LEAD_ROLE
    from ouroboros.server_window import physical_statement, private_host

    evidence, route, limit = state.evidence, state.route, record.total
    role = route.get("model_role", "main")
    builtin_lead = role == LEAD_ROLE and route.get("provider") == "local" and route.get("use_local")
    if (not isinstance(evidence, ce.CapabilityEvidence) or not limit or record.limiting.kind != "total"
            or (role != "main" and not builtin_lead) or route.get("bound_role_window") is not None):
        return None
    target = route.get("_resolved_target") or {}
    old_serving = WindowLimit(**evidence.server_window) if evidence.server_window else limit
    serving = old_serving if old_serving.kind == "total" and physical_statement(
        {"source": old_serving.source, "provider": route["provider"]}) else None
    if evidence.server_window.get("kind") == "input" and record.input is None:
        return None  # a trial cannot establish the provider's independent input ceiling
    native = record.load
    if native is not None:
        held = target.get("ollama_record") or (snapshot.get("native_protocols") or {}).get(native_target_key(target)) or {}
        if role != "main" or not (state.bound and (serving or record.next_load) and isinstance(held, dict)):
            return None
        local, maximum = ollama_window_advice_facts({**target, "ollama_record": held})
        return ("ollama_window", serving, native, WindowLimit(maximum, "total", "model_maximum")) if local and maximum else None
    if route["provider"] == "openai-compatible" and private_host(route.get("base_url")) and not serving:
        return None  # a local server's unknown buffer is not adjustable by declaring a larger role window
    if route.get("use_local") and not (serving and serving.instance_id):
        return None
    if route.get("use_local") and limit.tokens == serving.tokens:
        manual = next((row for row in record.declared if row.source == ce.SOURCE_USER_SETTING), None)
        return "local_context", serving, None, manual  # the physical buffer, not the Main role's setting
    if role != "main":
        return None
    setting = "main_window" if state.bound and limit.source in {ce.SOURCE_USER_SETTING, ce.SOURCE_OWNER_ACK} else ""
    maximum = serving or (old_serving if old_serving.kind == "total" and old_serving.source in {
        ce.SOURCE_PROVIDER_METADATA, ce.SOURCE_SERVER_METADATA, "pool"} else None)
    return setting, serving, None, maximum


def _trial_frame(state, forms, edit, n, snapshot, tools, local_reply):
    from ouroboros.capability_evidence import SOURCE_LOCAL_HEALTH, with_role_window
    from ouroboros.context_budget import context_mode_limits
    from ouroboros.llm_ollama_policy import explicit_load_window

    setting, serving, native, maximum = edit
    prior = state.evidence
    output = state.output_reserve
    load = None if native is None else max(native, n)  # the same model's other roles still ask for their windows
    if native is not None:
        # Recompute the proposed load before clipping Main's own cap. Do not lend this plan the prior load's receipt.
        facts = {**prior.route_facts, "requested_load": load,
                 "next_load": explicit_load_window(load, maximum.tokens), "load_baseline": None}
        prior = replace(prior, server_window={}, route_facts=facts, window_sequence=0, window_sequence_route="",
                        window_read_id="", window_instance_id="")
    evidence = prior if setting == "local_context" else with_role_window(prior, n)
    if setting == "local_context":
        if prior.source == SOURCE_LOCAL_HEALTH:  # no separate manual declaration
            evidence = replace(prior, window_tokens=n, window_sequence=0, window_sequence_route="",
                               window_read_id="", window_instance_id="")
        output = local_reply(serving_window=n)
        if n != serving.tokens:
            stamp = replace(serving, tokens=n, sequence=0, sequence_route="", instance_id="", read_id="")
            evidence = replace(evidence, server_window=asdict(stamp))
    reply = context_mode_limits(forms.preferred, forms.preferred, output, working_reserve_tokens=state.working_reserve)[1]
    frame = resolve_window(evidence, reply, bound=state.bound, observation_fp=state.window_record.route_fp,
                           publish=False, load=load, snapshot=snapshot)
    # The projector also reads the frame's evidence to bind the captured cold count to its route.
    trial = copy(state)
    trial.evidence, trial.window_record = evidence, frame
    trial.output_reserve, trial.known_window = output, frame.usable is not None
    trial.preferred_mode, trial.tool_frames = forms.preferred, tools
    return trial


def advise(unfit, state, forms, complete, view_kind, schemas, price, fit, *, whole_refusal, task, env, registry, local_reply):
    """Only a successful fit and first admission may name a window. Failed corrections grow geometrically to a bound."""
    from ouroboros.capability_evidence import _store_path, canonical_evidence_root, main_density_witnesses
    from ouroboros.section_floor import predicted_section
    from ouroboros.tool_policy import configured_standing_tools, select_tool_schemas
    from ouroboros.utils import json_snapshot

    if not (unfit.physical and whole_refusal.physical and (unfit.memory_measured or whole_refusal.memory_measured)
            and not unfit.required_book_tokens):
        return
    # Retry starts with the full input, not the exact-input pointer the actual refusal may describe.
    record = replace(state.window_record, reserve=whole_refusal.response_reserve_tokens)
    if record.limiting is None or record.limiting.kind != "total":
        return
    root = canonical_evidence_root()
    try:
        snapshot = json_snapshot(_store_path(root), strict=True) or {}
    except (OSError, ValueError):  # the evidence store is unreadable, not empty
        return
    if any(key in snapshot and not isinstance(snapshot[key], dict) for key in ("main_windows", "token_density", "native_protocols", "probes")):
        return
    density_store = snapshot.get("token_density", {})
    if any(isinstance(bucket, dict) and bucket.get("pairs") is not None and not isinstance(bucket["pairs"], list)
           for bucket in density_store.values()):
        return  # malformed witness bucket: keep the refusal without a forecast
    try:
        edit = _window_edit(state, snapshot, record)
        if edit is None:
            return
        setting, serving, native, maximum = edit
        evidence = state.evidence
        route_fp, model, provider = str(evidence.route_fp or ""), state.route["model"], state.route["provider"]
        sample = own_count(state.cold_sample, route_fp, forms.effort)
        if sample and sample[1] != view_kind:
            sample = None
        tokenizer = state.density_scope
        witnesses = main_density_witnesses(density_store, route_fp, model, view_kind, tokenizer=tokenizer)
        builtin = serving if state.route.get("use_local") else None

        @cache
        def density_at(size):
            return ((1.0, "cold_estimate") if state.window_basis == "estimator" else
                    start_density(root, route_fp, model, view_kind, size, sample, forms.effort,
                                  tokenizer=tokenizer, witnesses=witnesses))

        reference = captured_schema_reference(price.references) if price.references is not None else None
        frames = captured_tool_frames(schemas, dict(price.frames)) if state.tool_frames else None
        pins = () if frames else configured_standing_tools()
        tools_for = frames or (lambda mode: (list(select_tool_schemas(
            schemas or [], context_mode=mode, standing_pins=pins).schemas), []))
        wire = dict(provider=provider, reasoning_effort=forms.effort, base_url=state.route.get("base_url", ""),
                    api_surface=state.api_surface, schema_reference=reference)
        tail = _start_tail(task, env, registry)
        if tail is None:
            return
        counted = _observed_local_price(forms, builtin, wire) if builtin else (0, 0)
        if builtin and not (counted[0] or sample or witnesses[0]):
            return  # a cold estimator alone cannot size this machine
        widths = [int(row["prompt_chars"]) for pairs in witnesses for row, _ in pairs]
        if sample:
            widths.append(sample[2] * 4)
        # A witness applies for ceil(chars/8) <= raw <= floor(chars/2). Check both sides of each change.
        edges = {edge for chars in widths for start in (-(-chars // 8) - 1, chars // 2) for edge in (start, start + 1)}
        input_tokens = max(whole_refusal.estimated_input_tokens, counted[0])
        # Limit work to one more captured envelope at its highest eligible density. Budget for the reply a later
        # trial could actually ask for, not just the refused view's reserve. For a resizable buffer, bound the reply
        # before applying its local cap. Each trial still checks its own buffer and doubles the step after a miss.
        highest = max(1.0, density_at(None)[0], counted[0] / counted[1] if counted[1] else 0.0,
                      sample[3] if sample else 0.0, *(ratio for pairs in witnesses for _, ratio in pairs))
        reply = (_reply_ceiling(local_reply(use_local=False), record, 0, provider=provider)
                 if setting == "local_context" else
                 _reply_ceiling(state.output_reserve, record, builtin.tokens if builtin else 0, provider=provider))
        fixed_rows, reply_rows, clock_tokens = tail
        tail_bound = estimate_context_prompt_tokens(fixed_rows + reply_rows, **wire) + clock_tokens
        bound = _rounded(input_tokens + max(record.reserve, reply) + math.ceil((complete + tail_bound + _ROUNDING) * highest))
        capped = maximum is not None and (serving is not None or native is not None)
        if capped:
            bound = min(bound, maximum.tokens)
        if native is not None and record.total.tokens == maximum.tokens:
            unfit.other_limit = maximum  # the actual start already refused at the model's reported maximum
            return
        shown_limit = replace(record, reserve=unfit.response_reserve_tokens).limiting
        shown_key = statement_key(shown_limit) if shown_limit is not None else None
        value, step = min(bound, _rounded(input_tokens + record.reserve)), _ROUNDING
        while value > record.total.tokens:
            trial = _trial_frame(state, forms, edit, value, snapshot, frames, local_reply)
            if not trial.known_window or not trial.window_record.total:
                return
            trial.ratio, basis = density_at(min(complete, trial.window_record.usable or complete))
            if builtin and basis == "cold_estimate" and not counted[0]:
                return
            try:
                view = fit(trial, retain=predicted_section, schema_reference=reference, standing_pins=pins)
            except MinimumViewUnfit as again:
                if not again.physical or again.required_book_tokens:
                    return
                short = max(again.deficit_tokens, again.work_room_deficit_tokens if not again.memory_measured else 0)
                binding = replace(trial.window_record, reserve=again.response_reserve_tokens).limiting
            else:
                checked_serving = (value if setting == "local_context" else builtin.tokens) if builtin else 0
                short, binding = _first_request(trial, forms, view, tools_for, wire, counted, density_at, edges, tail,
                                                native, checked_serving)
                if not short:
                    unfit.retry_limit_tokens = value
                    if maximum is None or value <= maximum.tokens:
                        unfit.retry_window_setting = setting
                    elif statement_key(maximum) != shown_key:
                        unfit.other_limit = maximum  # a larger Main declaration would not enlarge this provider's window
                    return
            if binding is not None and (binding.kind == "input" or binding.tokens < value):
                load = trial.window_record.load
                if load is not None and binding.source == "refusal" and load < maximum.tokens:
                    # plan_load uses a refusal only after the observation for this exact load intent.
                    # Skip past that intent, including a shared role's larger request, if num_ctx can grow.
                    value = min(maximum.tokens, _rounded(load + 1))
                    bound = max(bound, value)
                    continue
                if statement_key(binding) != shown_key:
                    unfit.other_limit = binding
                return
            if value == bound or short <= 0:
                if capped and value == maximum.tokens and short > 0:
                    unfit.other_limit = maximum
                return
            value, step = min(bound, _rounded(value + max(short, step))), 2 * step
    except UncapturedStartToolShape:
        return  # the needed schema shape or comparable local price was not observed
