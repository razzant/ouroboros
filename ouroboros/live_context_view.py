"""Applies the context view the mind chose and its changed notes to a live call at a quiet moment, and judges when a
new connection is due.

Live boundaries around the ordinary observed/authored context-view owners."""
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
        opening = evidence.get('opening_fit') or evidence['fit']  # the sealed wire's own measurement, beside its hash
        receipt['sent_fit'] = {**opening['measurement'], 'wire_sha256': evidence['wire_sha256']}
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
        """None once another connection was adopted meanwhile (nothing is published or credited); else whether the
        observation states held notes."""
        if getattr(owner, '_connection_view', view) is not view:
            return None
        publish_context_observation(owner.ctx, observation, view.ctx)
        return _states_held_notes(observation['messages'])
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        observation = calculate()  # synchronous callers have no media loop
        stated = publish(observation)
        if stated is not None and _reads_staged(owner):
            _credit_reads(owner, held)
        if stated:
            _credit_held_notes(owner, observation, held)
        return
    previous_job = getattr(owner, '_exposure_job', None)
    async def record():
        if previous_job is not None:
            await previous_job
        observation = await asyncio.to_thread(calculate)
        stated = publish(observation)
        if stated is not None and _reads_staged(owner):
            await asyncio.to_thread(_credit_reads, owner, held)  # digests of the delivered text: off the media loop
        if stated:
            async with owner._tools_lock:  # the relay's appends hold this lock too
                if getattr(owner, '_connection_view', view) is view:
                    await asyncio.to_thread(_credit_held_notes, owner, observation, held)
    owner._exposure_job = asyncio.create_task(record())


def _reads_staged(owner):
    from ouroboros.memory_reading import reads_staged
    return reads_staged(owner.ctx)


def _credit_reads(owner, delivered_rows):
    """What an exposure proves of the call's exact reads (``memory_read``), as an accepted request does for an ordinary
    round (``memory_reading.note_view``): a staged result these delivered rows hold whole is read, so the call may
    stand over what it read (its human's words in this call among them). A result still queued is not among the rows;
    a superseded connection's never reaches here; a result cut short credits only what it held whole."""
    from ouroboros.memory_reading import note_delivered
    note_delivered(owner.ctx, delivered_rows)


def _states_held_notes(rows):
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY
    from ouroboros.held_note_relay import HEAD_CHANGES_KIND, SOURCE_ROWS_KIND
    return any(row.get(HOST_CONTEXT_KIND_KEY) in (HEAD_CHANGES_KIND, SOURCE_ROWS_KIND) for row in rows)


def _relay_context(ctx, **shown):
    """``ctx`` as my held notes' relay reads it at a Live boundary, ``shown`` in place of what the call has published,
    with the carry-back of what the relay itself set there: its record stays on the call's own context."""
    seen = copy.copy(ctx)
    for name, value in shown.items():
        setattr(seen, name, value)
    given = dict(vars(seen))

    def keep():
        for name, value in vars(seen).items():
            if given.get(name, given) is not value:
                setattr(ctx, name, value)
    return seen, keep


def _credit_held_notes(owner, observation, delivered_rows):
    """What an exposure proves of the rows my held notes' relay stated, as an accepted request does for an ordinary
    round (``held_note_relay.credit_sent``): read against this observation itself, whatever was published since."""
    from ouroboros.held_note_relay import credit_sent
    credit_sent(owner.ctx, observation=observation, delivered_rows=delivered_rows)


def held_note_changes(host, *, plan=None, measure=None, mandatory=False):
    """The ordinary round tail's held-note relay (``held_note_relay.append_held_changes``) at a boundary of this call
    that already carries rows to the engine: opening, adoption, room mail, a responding offer or an adapter's explicit
    ordinary response boundary.
    Under the tool lock, on a worker. Returns the rows it appended to the call's history;
    that boundary delivers them, and none asks for a response. ``plan`` is an adopting candidate's while the published
    one is still its predecessor's: the relay reads the projection that will carry its rows. ``mandatory`` (the relay's
    least form past a crowded window) is for a boundary whose request is then fitted or refused as a whole, or a
    serving connection the bundled call lets the engine's own admission judge (``_serving_held_changes``).
    An adapter that cannot ask again at its own writes (``source_rows_wait``) is handed no source row here: those
    the relay states leave at once, unpriced, and their positions stay owed; heads and notices travel."""
    from ouroboros.held_note_relay import _source_stated, append_held_changes
    before = list(host.messages)
    known = set(map(id, before))
    ctx, keep = _relay_context(host.ctx, **({} if plan is None else dict(
        context_fit_plan=plan, active_context_mode=plan.initial_mode, messages=host.messages)))
    wait = source_rows_wait(host)
    if wait and measure is not None:
        priced = measure

        def measure(candidate):
            return priced([row for row in candidate if id(row) in known or _source_stated(row) is None])
    append_held_changes(ctx, host.messages, measure=measure, mandatory=mandatory)
    if wait:
        from ouroboros.context_budget import HOST_TEXT_SHA_KEY
        _owed_again(ctx, host.messages, {row.get(HOST_TEXT_SHA_KEY) for row in before if isinstance(row, dict)})
    keep()
    return [row for row in host.messages if id(row) not in known]


def source_rows_wait(host):
    """Whether this call's adapter does not ask again at its own writes (it declares no ``checks_rows_at_write``; each
    lease records what its fitted session declares, ``live_connections``). A write it buffers or delays could then
    carry a source row of mine whose link is no longer heard, so no boundary of the call hands it one that no provider
    holds and no accepted request carried: such rows stay owed for the next ordinary request. Unknown before the
    call's first fit: that opening is checked before its connection opens and fitted again without them."""
    return getattr(getattr(host, '_connection_owner', None) or host, '_rows_checked_at_write', True) is False


def _owed_again(ctx, rows, retained):
    """Take every source row of mine out of ``rows`` that no accepted request carried and ``retained`` does not name,
    as if no link were heard now (``held_note_relay._withdraw_unaccepted``): its positions are owed again. The rows
    ``rows`` hold decide, never the relay record's ``shown`` (``revalidate_restored`` reads the same)."""
    from ouroboros.held_note_relay import _withdraw_unaccepted
    _withdraw_unaccepted(ctx, rows, {}, retained_digests=retained)


def _serving_held_changes(host, rows=()):
    """What my held notes owe at a serving connection's boundary, priced with ``rows`` it delivers beside them.

    Crowded, a call that serves past its estimate (``state["serving_policy"]``, as a saved tool range does) sends the
    relay's least form, a head no reader of mine reads whole, and the engine's own refusal of that write is the real
    capacity refusal. A host without that policy adds only what fits, and asks the coming fit (``state["refit"]``) to
    price the rest whole or refuse: what waits is never dropped."""
    crowded = []

    def measure(candidate, base=len(host.messages)):
        room = serving_delivery_room(host, [*candidate[base:], *rows], host.schemas)
        window, reserve = serving_frame(host)
        if room is not None and room < 0:
            crowded.append(room)
        return {} if room is None else dict(capacity_total_tokens=window, response_reserve_tokens=reserve,
                                            estimated_input_tokens=window - reserve - room)
    state = getattr(host, 'state', None) or {}
    serving = bool(state.get('serving_policy'))
    held = held_note_changes(host, measure=measure, mandatory=serving)
    if crowded and not serving:
        state['refit'] = True
    return held


def delivered_held_digests(host):
    """The exact bindings (``HOST_TEXT_SHA_KEY``) of my held source rows a provider of this call holds: those the last
    adopted connection's opening sealed (``_opening_held``; a native resume keeps its predecessor's) and those its
    adapter's own delivery record holds after a successful write (``held_context_rows``, whose rows keep the binding as
    a Live delivery mark: ``realtime_setup._held_marks``). Presence in the call's history or a transcript is not
    delivery."""
    from ouroboros.context_budget import HOST_TEXT_SHA_KEY
    view = getattr(host, '_connection_view', None)
    session = getattr(view, '_context_session', None)
    return getattr(view, '_opening_held', frozenset()) | {
        row[HOST_TEXT_SHA_KEY] for row in getattr(session, 'held_context_rows', None) or ()
        if isinstance(row, dict) and isinstance(row.get(HOST_TEXT_SHA_KEY), str)}


def _withdrawn(host, rows, ctx=None, held=frozenset()):
    """``rows`` less my undelivered source rows not heard now (``held_note_relay.revalidate_restored`` with the
    delivered bindings retained, ``held`` among them), on the relay state of ``ctx`` (default ``host.ctx``). With none
    undelivered the links are not read. For an adapter that cannot ask again at its own writes (``source_rows_wait``)
    none of them counts as heard: every one no accepted request carried leaves."""
    from ouroboros.held_note_relay import revalidate_restored
    kept, delivered = list(rows), delivered_held_digests(host) | held
    if held_source_digests(kept) - delivered:
        if source_rows_wait(host):
            _owed_again(host.ctx if ctx is None else ctx, kept, delivered)
        else:
            revalidate_restored(host.ctx if ctx is None else ctx, kept, retained_digests=delivered)
    return kept


def withdraw_unsent_held_rows(host, held=frozenset()):
    """Before any connection seals the call's history, before a delayed delivery and before an adoption's catch-up,
    the source rows of mine that no provider of this call holds (``delivered_held_digests``; ``held``: an adopted
    candidate's own opening) stand only under the links heard now; delivered words are history and stay. Under the
    tool lock, on a worker."""
    _withdraw_unwritten(host)
    kept = _withdrawn(host, host.messages, held=held)
    if len(kept) != len(host.messages):
        host.messages[:] = kept
        host._context_changed()


def unsent_context_rows(host, rows):
    """My source rows among ``rows`` a delivery took down unwritten or with an unknown outcome (an adapter queue's
    check, a failed offer) were not delivered: the next boundary under the tool lock withdraws them, so the positions
    they covered are owed again and come under the link that stands then; nothing replays them. Synchronous."""
    from ouroboros.context_budget import HOST_TEXT_SHA_KEY
    digests = {row[HOST_TEXT_SHA_KEY] for row in rows if isinstance(row, dict) and isinstance(row.get(HOST_TEXT_SHA_KEY), str)}
    if digests:
        _unwritten(host).update(digests)


def _unwritten(host):
    found = getattr(host, '_unwritten_held', None)
    if found is None:
        found = host._unwritten_held = set()
    return found


def _withdraw_unwritten(host):
    """What ``unsent_context_rows`` recorded and no provider of this call holds after all leaves the call's history and
    my relay's record, as a row no accepted request carried does (``held_note_relay._withdraw_unaccepted``); every
    other row stands. Under the tool lock, on a worker."""
    from ouroboros.context_budget import HOST_TEXT_SHA_KEY
    from ouroboros.held_note_relay import _withdraw_unaccepted
    unwritten = _unwritten(host)
    taken = set(unwritten)
    if not taken:
        return
    others = {row.get(HOST_TEXT_SHA_KEY) for row in host.messages if isinstance(row, dict)} - (
        taken - delivered_held_digests(host))
    before = len(host.messages)
    _withdraw_unaccepted(host.ctx, host.messages, {}, retained_digests=others)
    unwritten.difference_update(taken)
    if len(host.messages) != before:
        host._context_changed()


def held_source_digests(rows):
    """The exact bindings of my held source rows among ``rows``; an opening's are its delivery record beside the
    adapter's ``held_context_rows``."""
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, HOST_TEXT_SHA_KEY
    from ouroboros.held_note_sources import SOURCE_ROWS_KIND
    return frozenset(row[HOST_TEXT_SHA_KEY] for row in rows if isinstance(row, dict)
                     and row.get(HOST_CONTEXT_KIND_KEY) == SOURCE_ROWS_KIND
                     and isinstance(row.get(HOST_TEXT_SHA_KEY), str))


def sealed_rows_unheard(host, view):
    """Whether the opening ``view`` sealed holds an undelivered source row of mine no longer heard, judged on copies of
    its relay state and rows: that opening is fitted again rather than sent. Under the tool lock, on a worker."""
    return len(_withdrawn(host, view.messages, copy_held_note_state(view.ctx))) != len(view.messages)


async def opening_still_heard(view):
    """Raise ``prepared_stale`` while the opening ``view`` sealed holds such a row (``sealed_rows_unheard``): before
    its connection opens and, bound by ``guard_opening_writes``, as the last await before an opening write that carries
    a row ``opening_unproved`` names, so that row is never written; the connection closes and the opening is fitted
    again. The tool lock is held for the read only; that write's own send lock is the candidate's alone."""
    import asyncio

    from ouroboros.contracts.realtime import RealtimeSetupError
    from ouroboros.realtime_session import joined

    host = view._connection_owner
    async with host._tools_lock:
        if await joined(asyncio.to_thread(sealed_rows_unheard, host, view)):
            raise RealtimeSetupError('prepared_stale', 'a sealed source row is no longer heard')


def opening_unproved(view):
    """Where the input the opening ``view`` sealed holds my held source rows that no provider of this call is proved
    to hold (``delivered_held_digests``): their ``messages_json`` positions, one selected row per canonical row
    (``realtime_setup.rows_for_engine``). Only an opening write that carries one of them is checked again."""
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, HOST_TEXT_SHA_KEY
    from ouroboros.held_note_sources import SOURCE_ROWS_KIND

    delivered = delivered_held_digests(view._connection_owner)
    return frozenset(place for place, row in enumerate(view.messages) if isinstance(row, dict)
                     and row.get(HOST_CONTEXT_KIND_KEY) == SOURCE_ROWS_KIND
                     and isinstance(row.get(HOST_TEXT_SHA_KEY), str) and row[HOST_TEXT_SHA_KEY] not in delivered)


def guard_opening_writes(view, session):
    """An adapter that declares ``checks_rows_at_write`` checks again (``opening_still_heard``) inside its own opening
    write that carries a row ``opening_unproved`` names (``JsonSession.write_opening_rows``). In process only: nothing
    reaches the wire."""
    from functools import partial

    session._opening_unproved = opening_unproved(view)
    session._before_opening_write = partial(opening_still_heard, view)


async def standing_context_rows(host, rows):
    """``rows`` a delayed delivery is about to write, less my source rows withdrawn now (``withdraw_unsent_held_rows``),
    matched by their exact binding; the caller awaits nothing after this before its write."""
    import asyncio

    from ouroboros.context_budget import HOST_TEXT_SHA_KEY
    from ouroboros.realtime_session import joined

    def held(row):
        return isinstance(row, dict) and isinstance(row.get(HOST_TEXT_SHA_KEY), str)
    if not any(map(held, rows)):
        return list(rows)
    async with host._tools_lock:
        await joined(asyncio.to_thread(withdraw_unsent_held_rows, host))
        standing = {row[HOST_TEXT_SHA_KEY] for row in host.messages if held(row)}
    return [row for row in rows if not held(row) or row[HOST_TEXT_SHA_KEY] in standing]


async def queued_context_rows(view, rows):
    """The marked rows one adapter write carries, read as the last await before that write
    (``JsonSession.write_rows``, under the session's send lock). Adoption can call send under the tool lock, so check
    a private relay snapshot on a worker, without taking that lock or editing the call's history or relay state.
    The queue owns the attempted rows, not authority: read exact canonical bindings, not provider projections."""
    import asyncio

    from ouroboros.context_budget import HOST_TEXT_SHA_KEY
    from ouroboros.held_note_relay import revalidate_restored
    from ouroboros.realtime_session import joined

    host = view._connection_owner
    pending = {digest for row in rows if isinstance(digest := row.get(HOST_TEXT_SHA_KEY), str)}
    delivered = delivered_held_digests(host) | view._opening_held
    unchecked = pending - delivered
    if not unchecked:
        return rows
    canonical = [row for row in host.messages if row.get(HOST_TEXT_SHA_KEY) in unchecked]
    if canonical:
        await joined(asyncio.to_thread(revalidate_restored, copy_held_note_state(host.ctx), canonical))
    standing = {row.get(HOST_TEXT_SHA_KEY) for row in host.messages}
    allowed = delivered | (held_source_digests(canonical) & standing)
    unsent_context_rows(host, [row for row in rows if row.get(HOST_TEXT_SHA_KEY) in pending - allowed])  # owed again
    return tuple(row for row in rows if row.get(HOST_TEXT_SHA_KEY) not in pending or row[HOST_TEXT_SHA_KEY] in allowed)


def _relay_fields():
    from ouroboros.held_note_relay import STATE_ATTR, _READ_ATTR
    from ouroboros.held_notes import SEED_ATTR

    return STATE_ATTR, _READ_ATTR, SEED_ATTR


def copy_held_note_state(ctx):
    """One provisional Live boundary owns its state until it is selected. Its read cache starts from the call's (the
    shelf stamp, the notices already said), its two mutable members copied; the rest is read-only and stays shared."""
    state, read, _seed = _relay_fields()
    trial = copy.copy(ctx)
    setattr(trial, state, copy.deepcopy(getattr(ctx, state, None)))
    cache = getattr(ctx, read, None)
    setattr(trial, read, {**cache, **{key: copy.copy(cache[key]) for key in ('quiet', 'named') if key in cache}}
            if isinstance(cache, dict) else None)
    return trial


def adopt_held_note_state(target, selected):
    for key in _relay_fields():
        if hasattr(selected, key):
            setattr(target, key, getattr(selected, key))


def fit_opening_held_notes(host, plan, rows, measure):
    """A fresh sequential opening (``live_connections``: no connection serves while it fits) prices what my held notes
    owe before its start room, admission and recovery: the rows join ``rows`` as a round's tail joins its request, in
    their least form past the window when crowded (``mandatory``), and the ladder then fits or refuses the complete
    candidate. Returns the candidate; the view adopts the relay's record only when it added rows."""
    trial = copy.copy(host)
    trial.messages = list(rows)
    if held_note_changes(trial, plan=plan, mandatory=True, measure=measure):
        host._held_in_opening = True
    return trial.messages


async def offer_context_rows(host, session, rows, quiet):
    """Prepend held changes to one already due ContextUpdate, never turn a quiet read into an offer."""
    import asyncio

    from ouroboros.realtime_session import joined
    from ouroboros.realtime_setup import rows_for_engine

    await drain_exposure(host)
    async with host._tools_lock:
        view = host._connection_view
        if not quiet() or getattr(view, '_context_session', None) is not session:
            return None
        await joined(asyncio.to_thread(_withdraw_unwritten, host))
        revision = host._history_version
        trial = copy.copy(host)
        trial.ctx, trial.messages = copy_held_note_state(host.ctx), list(host.messages)
        held = await joined(asyncio.to_thread(_serving_held_changes, trial, rows))
        if not quiet() or host._connection_view is not view or host._history_version != revision:
            return None
        adopt_held_note_state(host.ctx, trial.ctx)
        if held:
            host.messages[:] = trial.messages
            host._context_changed()
        return rows_for_engine(held, vision=host.model.vision, schemas=view.schemas)


def take_room_mail(host, rows):
    """Room mail joins the call's history behind the held changes in the same delivery, owner's words last."""
    _withdraw_unwritten(host)
    held = _serving_held_changes(host, rows) if rows else []
    host.messages.extend(rows)
    return [*held, *rows]


async def native_answer_rows(view):
    """A serving adapter asks only before an already owed native response. Reading and fitting stay off its audio path."""
    import asyncio

    from ouroboros.realtime_session import joined
    from ouroboros.realtime_setup import rows_for_engine

    host = view._connection_owner
    await drain_exposure(host)
    async with host._tools_lock:
        if host._connection_view is not view:
            return []

        def state():
            _withdraw_unwritten(host)
            rows = _serving_held_changes(host)
            if rows:
                host._context_changed()
            return rows_for_engine(rows, vision=host.model.vision, schemas=host.schemas)

        return await joined(asyncio.to_thread(state))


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
    refusal). The estimator route keeps its admission line, the window less its working reserve. Checked first: under
    that policy a serving connection whose session declares ``serves_past_window`` (Grok), on any route, has no host
    size line, (None, 0); its declared window is a planning figure, not an enforced serving limit, and the engine's own
    refusal or close still acts.
    """
    facts = host.model.facts
    if host.state.get('serving_policy') and serves_past_window(host):
        return None, 0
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


def serves_past_window(host):
    """The serving connection's adapter declares that past its window the engine keeps serving (additive, default off)."""
    view = getattr(host, '_connection_view', None) or host
    return bool(getattr(getattr(view, '_context_session', None), 'serves_past_window', False))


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
            f"crossed this engine's declared window of {window:,}. Since this connection opened, the host has cut none "
            f"of its history to fit that window; whether the engine still keeps the earliest words past its window, or "
            f"compresses them, it does not report.{known} This room's record keeps every recorded word and memory_read "
            "reads it. Folding my memory into my own shorter tellings can help a fresh connection fit.")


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
        return None  # no window declared, or none enforced: a route serving past its window (serves_past_window)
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
    from ouroboros.tool_result_delivery import reader_text, render_result_view, source_reader
    saved = getattr(host, '_tool_delivery_fallbacks', {})
    reader = any(schema.get('function', {}).get('name') == 'read_file' for schema in schemas) and source_reader(host.ctx)
    replacements = {}
    for row in rows:
        if row.get('tool_call_id') not in saved:
            continue
        result, view = saved[row['tool_call_id']]
        allocation = view['result_source_view']
        start, end = allocation['omitted_ranges'][0]
        full = reader_text(result['result'])
        text, cut = render_result_view(full, head_chars=start, tail_chars=len(full)-end,
            tool_name=result['fn_name'], source_ref=view['result_source_ref'],
            facts=allocation['facts'], delivery=allocation.get('delivery'), reader_available=reader)
        if not cut or host.state.get('serving_policy') and not cut.get('read_omitted'):
            continue  # the serving connection without a reader for this exact middle takes the whole
        replacements[row['tool_call_id']] = _call_tool_row(result, {**view, 'result':text}, reader_available=bool(reader))
    if not replacements:
        return None
    candidate = [copy.deepcopy(replacements.get(row.get('tool_call_id'), row)) for row in rows]
    if host.state.get('serving_policy'):
        return candidate  # the bundled driver: with no fit coming, the saved range goes whatever the estimate says
    view = copy.copy(host)  # the public contract: a fitting range, else none
    view.messages = [replacements.get(row.get('tool_call_id'), row) for row in host.messages]
    return candidate if serving_delivery_fits(view, candidate, schemas) else None
