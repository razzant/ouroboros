"""Live boundaries around the ordinary observed/authored context-view owners."""
from __future__ import annotations

import copy


def pending_context_view(host):
    return (getattr(host.ctx, '_pending_compaction', None) is not None
            or getattr(host.ctx, '_pending_tool_schema_names', None) is not None)


def record_session_view(host, evidence, manifest_ref):
    """An opened connection supplies inspect; a usable response establishes exposure."""
    from ouroboros.tools.compact_context import record_context_view

    record_context_view(host.ctx, host.messages, host.schemas, fit_measurement=evidence['fit']['measurement'])
    # The send seal's manifest reference carries the delivered lead fact; any other reference names none.
    host.ctx._last_context_observation.update(
        work_room=copy.deepcopy(evidence['work_room']), physical_source_ref=manifest_ref,
        chronicle_lead_rule=manifest_ref.get('chronicle_lead_rule') if isinstance(manifest_ref, dict) else None)
    if evidence['work_room'].get('reason') == 'start_room_shortfall' and host.ctx.emit_progress_fn:
        # The progress notice reaches the owner even when the physical candidate
        # cannot accommodate another in-model notice without losing held content.
        host.ctx.emit_progress_fn(evidence['work_room']['detail'])
    receipt = getattr(host.ctx, '_context_view_receipt', None)
    if receipt and receipt.get('status') == 'applied':
        receipt['sent_fit'] = {**evidence['fit']['measurement'], 'wire_sha256': evidence['wire_sha256']}
    if not host._session_opened:
        from ouroboros.loop import _note_low_start
        _note_low_start(host.ctx, host.plan, host.ctx.active_context_mode, host.ctx.task_id, host.event_queue)
    host._session_opened = True


def record_live_exposure(view, response_id):
    """Usable answers expose only rows delivered by this adopted connection.

    Native adapters add rows after their delivery boundary, never while commands
    are queued behind speech. A speculative or retired connection cannot teach
    the current observed view. Setup alone still supplies inspect, not exposure.
    """
    from ouroboros.context_compaction import exposed_context_units
    from ouroboros.tools.compact_context import publish_context_observation, record_context_view
    owner = getattr(view, '_connection_owner', view)
    session = getattr(view, '_context_session', None)
    if session is None or getattr(owner, '_connection_view', view) is not view:
        return
    held = getattr(session, 'response_context_rows', {}).pop(response_id, None)
    if held is None:
        return  # older plugins supply no delivery evidence; unknown stays unknown
    delivered_call_tool_results(owner, held)
    # Snapshot on the boundary; hashing belongs to a worker, never the media loop.
    import asyncio
    previous = getattr(owner.ctx, '_last_context_observation', None) or {}
    inherited = copy.deepcopy({key: previous[key] for key in
        ('work_room', 'physical_source_ref', 'chronicle_lead_rule', 'fit_measurement') if key in previous})
    context, rows, schemas = copy.copy(owner.ctx), copy.deepcopy(owner.messages), copy.deepcopy(owner.schemas)
    context._last_context_observation = None
    def calculate():
        record_context_view(context, rows, schemas, fit_measurement=inherited.get('fit_measurement'))
        context._last_context_observation.update(
            exposed_units=list(exposed_context_units(rows, held)), exposure_basis='live_delivered_rows', **inherited)
        return context._last_context_observation
    def publish(observation):
        if getattr(owner, '_connection_view', view) is view:
            publish_context_observation(owner.ctx, observation, view.ctx)
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        publish(calculate())  # synchronous callers have no media loop
        return
    previous_job = getattr(owner, '_exposure_job', None)
    async def record():
        if previous_job is not None:
            await previous_job
        publish(await asyncio.to_thread(calculate))
    owner._exposure_job = asyncio.create_task(record())


async def drain_exposure(host):
    from ouroboros.realtime_session import joined
    job = getattr(host, '_exposure_job', None)
    if job is not None:
        await joined(job)


def serving_frame(host):
    """The window a connection is compared against, and the reserve kept inside it: (window, reserve).

    By default the conservative public frame: the resolved window with its whole reserve held back. A feature that
    opts into serving at its host boundary (``state["serving_policy"]``, the bundled call) plans a serving connection
    against the window itself on provider-token routes: the declared total, or once an acceptance superseded it, that
    accepted input plus the route's working reserve (scheduling only: never saved as an admission, never added to a
    refusal). The estimator route keeps its admission line, the window less its working reserve.
    """
    facts = host.model.facts
    window, reserve = facts.conversation_window_tokens, facts.working_reserve_tokens or 0
    record = host._renewal_window if host._renewal_window is not None and host._renewal_facts == facts else None
    if not (host.state.get('serving_policy') and facts.basis == 'provider'):
        return (record.total_equivalent, record.reserve) if record is not None else (window, reserve)
    if record is not None:
        limits = [record.total.tokens] if record.total else []
        if record.input:
            limits.append(record.input.tokens + (reserve if record.input.source == 'accepted' else 0))
        window = min(limits, default=window)
    return window, 0


def renewal_due(host):
    """Held input + pending history + growth + the frame's reserve against its window (``serving_frame``); equality
    serves in both frames, so one past it is due."""
    import math
    facts = host.model.facts
    window, reserve = serving_frame(host)
    if not window or not host._selected_raw_estimate and not host._held_input:
        return False
    density = getattr(host._physical_context, 'measurement_density', 1.0) if facts.basis == 'provider' else 1.0
    held = host._held_input or math.ceil(host._selected_raw_estimate * density)
    pending = math.ceil(max(0, host._history_estimate() - host._history_at_receipt) * density)
    need = held + pending + host._growth + reserve
    return need > window  # equality serves; a fit at the edge keeps its whole reserve (#4515)


def refit_snapshot(host):
    """What a fresh fit could do differently after one was refused: an authored view waiting or applied, the declared
    tools, the usable window (read live: a raised window needs no history edit), the newest act and the units the
    physical cut may spend (a completed exchange, or a newer owner turn, can free an older one). A caption that only
    lengthens the same turn moves none of them. The history-bound parts are computed once per revision."""
    from ouroboros.context_renewal import _cut_units
    version = getattr(host, '_history_version', 0)
    cached = getattr(host, '_refit_snapshot', None)
    if cached is None or cached[0] != version:
        messages = host.messages
        act = next((i for i in range(len(messages) - 1, -1, -1) if messages[i].get('role') in ('assistant', 'tool')), -1)
        cached = host._refit_snapshot = (version, (act, tuple(map(tuple, _cut_units(messages)[0]))))
    window = host._renewal_window
    return (pending_context_view(host), getattr(host, '_views_applied', 0),
            tuple(schema.get('function', {}).get('name') for schema in host.schemas),
            window.usable if window is not None else None, *cached[1])


def beyond_window_fact(host):
    """What the mind is told once its serving connection holds more than the engine's declared window (the driver
    tells each serving conversation once); None while it is inside."""
    facts = host.model.facts
    window, held = facts.conversation_window_tokens, host._held_input
    if not window or not held or held <= window:
        return None
    unit = ("tokens by the engine's own count" if facts.basis == 'provider'
            else "units of the host's own estimate (it counts no audio)")
    status = getattr(host, '_held_status', 'completed')
    answer = "a completed answer's receipt" if status == 'completed' else f"an answer receipt ({status})"
    known = (f" This engine's catalogue records an accepted input of {facts.accepted_input_tokens:,} tokens."
             if facts.accepted_input_tokens else "")
    # Only what the host did and what the engine reported: an engine may drop or compress early words past its window
    # (Gemini's own compression starts at its trigger), and the host is not told which.
    # It names the receipt it measured: the room records it at once, the wire may carry it after later receipts.
    return (f"A host fact for my own planning: this call's connection held {held:,} {unit} on {answer} that first "
            f"crossed this engine's declared window of {window:,}. The host has cut none of its history to fit that "
            f"window; whether the engine still keeps the earliest words past its window, or compresses them, it does "
            f"not report.{known} This room's record keeps every word and memory_read reads it. Folding my memory into "
            "my own shorter tellings lets a fresh connection fit.")


def at_line_fact(host):
    """What the mind is told once its serving connection, on a route the host measures by its own estimate, works at
    its admission line: the fit left it less working room than one exchange has grown it by (both the fit's and the
    receipts' own measurements). A fresh connection is fitted to the same line, so it gains nothing unless the
    mind folds; None otherwise."""
    facts = host.model.facts
    room = ((getattr(host.ctx, '_last_context_observation', None) or {}).get('work_room') or {}).get('remaining_tokens')
    if facts.basis != 'estimator' or room is None or not host._growth or room >= host._growth:
        return None
    window, reserve = serving_frame(host)
    return (f"A host fact for my own planning: this call's connection works at its line of {window - reserve:,} units of "
            f"the host's own estimate (it counts no audio), the engine's window less its working reserve. It was fitted "
            f"with {room:,} units of room, and one exchange here has grown it by {host._growth:,}, so a fresh "
            f"connection is due at its next exchange; it is fitted to the same line by setting aside the call's "
            f"earliest words (this room's record keeps every word and memory_read reads it), and gains no room by "
            f"itself. Folding my own memory into shorter tellings, with their addresses, would let the next one "
            f"breathe.")


def serving_delivery_fits(host, rows, schemas):
    room = serving_delivery_room(host, rows, schemas)
    return room is None or room >= 0


def serving_delivery_room(host, rows, schemas):
    """Price the serving connection's held input plus undelivered canonical growth.

    Its delivered catalog is authoritative after a failed declaration refit. New
    offer pointers not in canonical history are counted too; nothing is removed.
    """
    import math
    from collections import Counter
    from ouroboros.context_fit import estimate_context_prompt_tokens
    from ouroboros.llm_messages import project_wire_messages
    from ouroboros.contracts.realtime import canonical_json
    facts = host.model.facts
    window, reserve = serving_frame(host)
    if not window:
        return None  # no measured window has been declared
    density = getattr(host._physical_context, 'measurement_density', 1.0) if facts.basis == 'provider' else 1.0
    held = host._held_input or math.ceil(host._selected_raw_estimate * density)
    current = list(host.messages)
    counts = Counter(canonical_json(row) for row in project_wire_messages(current))
    for row, wire in zip(rows, project_wire_messages(rows)):
        if row.get('_canonical'):
            continue  # producer already recorded this offer, with its host-attribution wrapper
        key = canonical_json(wire)
        if counts[key]:
            counts[key] -= 1
        else:
            current.append(row)
    if host._session_instructions:
        current.append({'role': 'system', 'content': host._session_instructions})
    from ouroboros.realtime_setup import rows_for_engine
    current = rows_for_engine(current, vision=host.model.vision, schemas=schemas)
    rows = rows_for_engine(rows, vision=host.model.vision, schemas=schemas)
    # Fresh-fit growth floors/collapses images; live deliveries do neither.
    baseline = getattr(host, '_serving_history_at_receipt', None)
    if baseline is None:
        baseline = host._history_at_receipt
    pending = math.ceil(max(0, estimate_context_prompt_tokens(current, schemas) - baseline) * density)
    # A canonical fold cannot free the serving socket: price the delivery itself too.
    pending = max(pending, math.ceil(estimate_context_prompt_tokens(rows) * density))
    return window - held - pending - host._growth - reserve


def apply_context_view(host):
    """Called under the tool lock at the driver's quiet boundary; no new effect is dispatched."""
    from ouroboros.context_compaction import context_reclaim_transcript_sha256
    from ouroboros.loop_round_limits import _CompactionRoundContext, _run_authored_context_view
    from ouroboros.realtime_setup import measure_session_wire
    from ouroboros.tools.owner_delivery import publish_pending_owner_dialogue
    from ouroboros.contracts.realtime import canonical_json

    publish_pending_owner_dialogue(host.ctx, host.messages)
    pending = getattr(host.ctx, '_pending_compaction', None)
    selected_names = getattr(host.ctx, '_pending_tool_schema_names', None)
    if not pending_context_view(host):
        return False

    def measure(candidate, schemas):
        from ouroboros.tools.tool_discovery import update_resident_notice
        candidate = copy.deepcopy(candidate)
        if any(row.get('_host_context_kind') == 'tool_manifest' for row in candidate):
            update_resident_notice(host.tools, schemas, candidate)
        opened = getattr(getattr(host, '_connection_view', None) or host, '_context_session', None)
        _, _, evidence, _ = measure_session_wire(host, host.plan, candidate, schemas,
            host._view_session_factory, host._view_session_options, fresh=False, _room_fact=False,
            opening_allowance_tokens=(opened.output_bound_tokens or opened.selected.output_allowance_tokens) if opened else None)
        # Ordinary Main's authored-view policy: predictions inform dispatch;
        # they do not veto the mind's view. The next open still checks capacity.
        return {'accepted': True, 'strict_bound_proven': False,
                **evidence['fit']['measurement'], 'wire_sha256': evidence['wire_sha256']}

    before = measure(host.messages, host.schemas)
    old = context_reclaim_transcript_sha256(host.messages), copy.deepcopy(host.schemas)
    context = _CompactionRoundContext(host.tools, host.ctx.drive_root, host.ctx.drive_root / 'logs',
        host.ctx.task_id, host.rounds, host.event_queue, host.ctx.emit_progress_fn or (lambda text: None),
        host.schemas, measure, extra_tool_schemas=tuple({'type': 'function', 'function': {
            'name': tool.name, 'description': tool.description, 'parameters': dict(tool.parameters)}}
            for tool in host.call_tools.values()))
    candidate = _run_authored_context_view(host.messages, context, pending, selected_names)
    host.plan = host.ctx.context_fit_plan
    host.messages[:] = candidate
    host._views_applied = getattr(host, '_views_applied', 0) + 1
    host._context_changed()
    receipt = host.ctx._context_view_receipt
    receipt['fit_before'] = before
    host.observe('host', canonical_json({'type': 'call.context_view', 'receipt': receipt}))
    host.checkpoint('ready')
    return old != (context_reclaim_transcript_sha256(host.messages), host.schemas)


def record_response_context(host, key, usage, raw_usage, status):
    """Cost receipts may aggregate passes; only a physically possible input teaches residency."""
    from ouroboros.live_usage import input_token_witness
    facts = host.model.facts
    axes = [usage.get(axis) for axis in ('text_input_tokens', 'audio_input_tokens', 'image_input_tokens', 'video_input_tokens')]
    total = max(input_token_witness(raw_usage) or 0, sum(value for value in axes if type(value) is int and value >= 0))
    bounded = facts.basis == 'provider' and not facts.acceptance_can_raise
    # Physically possible: up to the engine's documented input (else what it accepted), so a cold-admitted prompt above
    # the window (e01, 118,821) teaches the density and asks for a fresh fit; aggregated multi-pass records beyond it
    # stay out. Acceptance is still learned only within the window. A route without a declared window bounds nothing.
    window = facts.conversation_window_tokens
    single = getattr(host, '_engine_input_tokens', None) or facts.accepted_input_tokens or 0
    supported = not (bounded and window and total > max(window, single))
    host._record_text_density(key, usage if supported else {}, raw_usage if supported else {})
    if status in {'completed', 'interrupted'}:
        record_live_exposure(host, key)
    if status == 'completed' and not (bounded and window and total > window):
        from ouroboros.realtime_setup import observe_live_input
        observe_live_input(host, raw_usage)
    measured = 0
    if facts.basis == 'estimator':
        measured = host._selected_raw_estimate + max(0, host._text_estimate() - host._selected_text_estimate)
    elif supported and total and all(value is None or type(value) is int and value >= 0 for value in axes):
        # A validated native total is held with or without a modality split; only text evidence teaches density.
        measured = total  # the engine's own prompt count when its modality split leaves framing out (G14: 1.5k)
    if measured:
        if host._held_input:
            host._growth = max(host._growth, measured - host._held_input)
        host._held_input, host._held_status = measured, status
        host._history_at_receipt = host._history_estimate()
        host._serving_history_at_receipt = host._serving_history_estimate()


def _call_tool_row(result, view, *, reader_available=True):
    from ouroboros.tool_result_delivery import with_delivery_note, with_producer_source, typed_result_facts
    from ouroboros.tool_result_record import TOOL_RESULT_RECORD_KEY, make_tool_result_record
    if not reader_available and result.get('producer_source_ref'):
        result = {**result, 'producer_source_ref': {
            key:value for key,value in result['producer_source_ref'].items() if key != 'read'}}
    text = with_delivery_note(result, with_producer_source(result, str(view['result'])))
    return {'role':'tool', 'tool_call_id':result['tool_call_id'], 'content':text,
            TOOL_RESULT_RECORD_KEY:make_tool_result_record(result, text, facts=typed_result_facts(result),
                                                           source_ref=view.get('result_source_ref') or {})}


def project_call_tool_results(host, ctx, results, messages, schemas, fit_candidate, trace, pending_messages=None):
    """Keep a complete result for the fresh fit; retain the ordinary range as fallback only."""
    from ouroboros.loop_tool_execution import _deliver_tool_results
    whole = [_call_tool_row(result, result) for result in results]
    if serving_delivery_fits(host, [*whole, *(pending_messages or [])], schemas):
        return results
    def measure(candidate, tools):
        facts = dict(fit_candidate(candidate, tools))
        room = serving_delivery_room(host, candidate[len(messages):], tools)
        window, reserve = serving_frame(host)  # the one measurement the room and the scheduler read
        if room is not None:
            facts.update(estimated_input_tokens=window-reserve-room, capacity_total_tokens=window,
                         target_total_tokens=window, response_reserve_tokens=reserve)
        return facts
    views = _deliver_tool_results(ctx, results, messages, schemas, measure, {}, pending_messages)
    saved = getattr(host, '_tool_delivery_fallbacks', None)
    if saved is None:
        saved = host._tool_delivery_fallbacks = {}
    projected = False
    for result, view in zip(results, views):
        # Only a range whose omitted text has an exact saved address: without one the whole body is the only deliverable.
        if view.get('result_partial') and view.get('result_source_status') == 'ready':
            saved[result['tool_call_id']] = result, view
            projected = True
    if projected:  # a saved range waits for a fresh fit to hold the whole; nothing projected asks for none
        host.state['refit'] = True
    return results  # receipts and the next fitted rows carry the complete effect, never a second execution


def delivered_call_tool_results(host, rows):
    """A whole delivery retires its send-only fallback, never its canonical result."""
    saved = getattr(host, '_tool_delivery_fallbacks', {})
    if not saved:
        return
    for row in rows:
        key = row.get('tool_call_id')
        if key in saved and row.get('content') == _call_tool_row(saved[key][0], saved[key][0])['content']:
            del saved[key]


def fallback_call_tool_results(host, rows, schemas):
    from ouroboros.tool_result_delivery import reader_text, render_result_view
    saved = getattr(host, '_tool_delivery_fallbacks', {})
    reader_available = any(schema.get('function', {}).get('name') == 'read_file' for schema in schemas)
    replacements = {}
    for row in rows:
        if row.get('tool_call_id') not in saved or not reader_available and host.state.get('serving_policy'):
            continue  # the serving connection without a reader for the omitted middle takes the whole
        result, view = saved[row['tool_call_id']]
        allocation = view['result_source_view']
        start, end = allocation['omitted_ranges'][0]
        full = reader_text(result['result'])
        text, _ = render_result_view(full, head_chars=start, tail_chars=len(full)-end,
            tool_name=result['fn_name'], source_ref=view['result_source_ref'],
            facts=allocation['facts'], delivery=allocation.get('delivery'), reader_available=reader_available)
        replacements[row['tool_call_id']] = _call_tool_row(result, {**view, 'result':text}, reader_available=reader_available)
    if not replacements:
        return None
    candidate = [copy.deepcopy(replacements.get(row.get('tool_call_id'), row)) for row in rows]
    if host.state.get('serving_policy'):
        return candidate  # the bundled driver: with no fit coming, the saved range goes whatever the estimate says
    view = copy.copy(host)  # the public contract: a fitting range, else none
    view.messages = [replacements.get(row.get('tool_call_id'), row) for row in host.messages]
    return candidate if serving_delivery_fits(view, candidate, schemas) else None
