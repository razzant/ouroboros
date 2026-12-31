"""Connection-owned fit, credentials and accounting while a call prepares its successor.

The call owns canonical history and effects. A connection fits a private snapshot;
only adoption publishes its projection. Native callbacks retain that connection's
physical/quote/window state through close, even after a successor starts serving.
"""
from __future__ import annotations

import asyncio
import copy
import time
from collections import deque
from contextlib import ExitStack
from contextvars import ContextVar, copy_context
from dataclasses import replace
from functools import partial

from websockets.exceptions import ConnectionClosed

from ouroboros.contracts.live_conversation import ContextUpdate
from ouroboros.contracts.realtime import RealtimeSetupError, canonical_json
from ouroboros.realtime_session import JsonSession, before_provider_connect, joined

CURRENT = ContextVar('live_connection', default=None)
OPENING_CHECK = ContextVar('live_opening_check', default=None)
_OPENING_ATTEMPT = ContextVar('live_opening_attempt', default=None)
FIELDS = ('plan', '_physical_context', '_renewal_window', '_renewal_facts', '_held_input', '_held_status', '_growth',
          '_history_at_receipt', '_serving_history_at_receipt', '_selected_text_estimate', '_selected_raw_estimate', '_session_instructions',
          '_density_input', '_engine_input_tokens', '_connection_quote', '_connection_accounting', '_meter_watermark', 'connection_number',
          '_view_session_factory', '_view_session_options', '_prepared_view', '_schemas_mode',
          '_history_tokens', '_history_cached_version', '_fitted_frame_rows')


def connection_for(host):
    if getattr(host, '_connection_owner', None) is not None:
        return None
    current = CURRENT.get()
    if current is not None and current._connection_owner is host:
        return current
    view = getattr(host, '_connection_view', None)
    return view if view is not None and view._connection_accounting else None


def publish(host, view):
    for name in FIELDS:
        if hasattr(view, name):
            setattr(host, name, getattr(view, name))
    host.ctx.context_fit_plan = view.plan
    host.ctx.active_context_mode = view.plan.initial_mode


class OpeningEnded(Exception):
    """An accepted End withdrew an unserved opening, not an error on the call."""


class OpeningBudgetExpired(RealtimeSetupError):
    def __init__(self):
        super().__init__('accounting_wait_expired', 'Could not check spending in time to open the next connection.')
        self.incumbent_checked = False


class OpeningBudgetWait:
    """One unsent replacement's window, owned by its caller across preparation and retries."""

    def __init__(self, *, successor):
        self.successor = successor
        self.until = None

    async def run(self, host, open_, *args):
        token = _OPENING_ATTEMPT.set((host, self))
        try:
            return await open_(*args)
        finally:
            _OPENING_ATTEMPT.reset(token)

    @classmethod
    def for_open(cls, host, *, ahead=False):
        scoped = _OPENING_ATTEMPT.get()
        if scoped is not None and scoped[0] is host:
            return scoped[1]
        return cls(successor=ahead or host._session_opened)

    def contended(self, owner):
        if self.successor and self.until is None:
            from ouroboros.config import get_task_idle_timeout_sec

            started = time.monotonic()
            if owner is not None and owner.task.get("_is_direct_chat"):  # a call: its serving connection goes on meanwhile
                self.until = started + float(get_task_idle_timeout_sec())

    def check_time(self):
        if self.until is not None and time.monotonic() >= self.until:
            raise OpeningBudgetExpired()


class WaitingReader:
    """Keep the native reader/meter alive until adoption, without dispatching events.

    Adoption takes the buffered batches and the one in-flight read before
    returning to direct reads. Cancelling a waiter never abandons that read.
    """

    def __init__(self, lease):
        self.lease = lease
        self.batches = deque()
        self.native_receive = lease.session.receive
        lease.session.receive = self.receive
        self.task = asyncio.create_task(self._read())

    async def _read(self):
        from ouroboros.realtime_session import transport_loss
        host = self.lease.host
        check = getattr(host, 'check_opening', host.check)
        while not self.lease.activate.done() and not getattr(host.hub, 'opening_ended', False):
            try:
                events = await self.native_receive()
            except (OSError, ConnectionClosed) as exc:
                if transport_loss(exc):
                    raise RealtimeSetupError('prepared_stale', 'prepared transport closed while waiting') from exc
                raise RealtimeSetupError('provider_closed', 'provider refused the prepared connection') from exc
            for event in events:
                if event.kind == 'closed':
                    code = 'prepared_stale' if event.data.get('transport_loss') else 'provider_closed'
                    raise RealtimeSetupError(code, event.data.get('detail') or 'prepared connection closed')
            if events:
                self.batches.append(events)
            try:
                await check()  # same ordinary limit, including this connection's meter, without an unsent deadline
            except OpeningEnded:
                return

    async def receive(self):
        if not self.batches:
            await asyncio.shield(self.task)
        if self.batches:
            return self.batches.popleft()
        return await self.native_receive()

    async def stop(self):
        self.task.cancel()
        await joined(asyncio.gather(self.task, return_exceptions=True))


class PreparedConnection:
    """An opened, silent lease. run adopts it once; close cancels and joins it.

    The lifecycle task owns extension registration and cleanup. Its consumer's
    result is released before close, so the next ready connection can serve while
    the retired one drains its final accounting. Host.finish joins every lease.
    """

    def __init__(self, host, options, *, ahead=False, budget_wait=None):
        from ouroboros.realtime_setup import _LoopWork

        self.host, self.options, self.ahead = host, options, ahead
        self.budget_wait = budget_wait or OpeningBudgetWait.for_open(host, ahead=ahead)
        loop = asyncio.get_running_loop()
        self.ready, self.activate, self.result = (loop.create_future() for _ in range(3))
        for future in (self.ready, self.result):
            future.add_done_callback(lambda f: None if f.cancelled() else f.exception())
        self._wire_retired, self._wire_close = asyncio.Event(), None
        self._closing = self._ended_opening = False
        self.work = _LoopWork()
        self.caught_up, self._catchup = False, None
        self.work.task = self.task = asyncio.create_task(self._lifetime())
        self.task.add_done_callback(self._cleanup_result)
        host._connection_tasks.append(self.task)

    def _cleanup_result(self, task):
        # Retired close may outlive its consumer. Observe its outcome even when
        # the active successor, rather than the original waiter, ends the call.
        error = None if task.cancelled() else task.exception()
        self._wire_retired.set()  # includes cancellation before the lease began
        if error is None and hasattr(self, 'view'):  # a close cancelled after its own write failed keeps that evidence
            error = self.host._connection_ledger.failures.get(str(self.view.connection_number))
        if error is not None and hasattr(self, 'connection'):
            self.connection['cleanup_failure'] = type(error).__name__
            # A settled candidate's only record: the host's own code, or the engine's numeric close code, never its text.
            code = error.code if isinstance(error, RealtimeSetupError) else getattr(getattr(error, 'rcvd', None), 'code', None)
            (getattr(self, 'view', None) or self._fit_source).observe('host', canonical_json({
                'type': 'call.connection_cleanup_failed', 'error_class': type(error).__name__,
                **({'code': str(code)} if code is not None else {})}))

    async def run(self, consume):
        # The adopted consumer polls before this connection declares its rates. Capture stays in the hub from
        # here until that Ready alone releases it; preparing ahead never withholds audio from the serving one.
        try:
            if not self.host.hub.opening_ended:
                self.host.hub.pause_input()
            if await asyncio.shield(self.ready) is None or self.host.hub.opening_ended:
                await self.retire()
                return None
            self.activate.set_result(consume)
            return await asyncio.shield(self.result)
        except asyncio.CancelledError:
            await self.retire()
            raise

    def stale(self):
        """Everything adoption would refuse, read while the serving connection still owns its socket (its last check
        runs after it is gone): the fitted prefix or tools changed, a tool batch completed, the account changed, or the
        measured append-only tail does not fit (``catch_up`` False). The consumer compares its promised options."""
        if not hasattr(self, 'source'):
            return False
        if self.reader is not None and self.reader.task.done():
            return True  # its transport closed, or its engine refused it, while it waited for the handoff
        from ouroboros.realtime_credentials import capture_session_credentials
        return (self._outgrown() or self.catch_up() is False or self.ahead
                and capture_session_credentials(self.host.turn, self.provider).scope != self.credentials.scope)

    def _outgrown(self):
        """The fitted prefix or the tools changed, or a row only a fit can carry arrived."""
        messages = self.host.messages
        return (messages[:len(self.source)] != self.source or self.host.schemas != self.source_schemas
                or any(self._refit_row(row) for row in messages[len(self.source):]))

    def _refit_row(self, row):
        """A row a new connection can hold only in its fitted setup: a completed call/result unit (as live items its
        call would be issued again; xAI also empties such an item's arguments), and the model's own answer on an engine
        whose live updates cannot make it the model's own (``context_updates_carry_model_role`` False: Gemini said
        it again), once per renewal (``close``)."""
        return bool(row.get('tool_calls') or row.get('role') == 'tool' or row.get('role') == 'assistant'
                    and not getattr(getattr(self, 'session', None), 'context_updates_carry_model_role', True)
                    and self.host.state.get('answer_refit_spent') != getattr(self.host, '_renewal_number', 0))

    def catch_up(self):
        """The current append-only tail's measured verdict: True fits (or nothing to catch up), False refused, None
        not yet measured. Adoption reuses the measurement while the tail is unchanged."""
        tail = self.host.messages[len(self.source):]
        return True if not tail else None if self._catchup is None or self._catchup[0] != tail else bool(self._catchup[1])

    async def measure_catch_up(self):
        tail = copy.deepcopy(self.host.messages[len(self.source):])
        self._catchup = (tail, await self._measure_tail(tail) if tail else None)

    def _tail_wire(self, tail):
        """This opened candidate with ``tail`` behind its fitted rows, sealed and priced: ``(request, evidence)``."""
        from ouroboros.realtime_setup import measure_session_wire, rows_for_engine
        view = self.view
        _, request, evidence, _ = measure_session_wire(
            view, view.plan, [*rows_for_engine(view.messages, vision=self.host.model.vision,
                fresh=not self.options.resume_handle, owner_mode=view.plan.preferred_mode, schemas=view.schemas), *tail],
            view.schemas, self.provider['session'], self.options, _room_fact=False, fresh=False, opening_allowance_tokens=(
                self.session.output_bound_tokens or self.session.selected.output_allowance_tokens))
        return request, evidence

    def _serves_past_window(self):
        # An append to an opened candidate is live conversation: on a route that serves past its window (under the
        # bundled call) it is measured for adoption but never refused for size; the setup itself met the fit ladder.
        return bool(self.host.state.get('serving_policy') and getattr(self.session, 'serves_past_window', False))

    async def _measure_tail(self, tail):
        from ouroboros.llm_attempt import main_context_fit_refusal
        request, evidence = await joined(asyncio.to_thread(self._tail_wire, tail))
        refused = main_context_fit_refusal(request) is not None and not self._serves_past_window()
        return None if refused else (request, evidence)

    async def _state_held_notes(self):
        """What my held notes owe by now joins a prepared candidate's adoption tail (``live_context_view.
        held_note_changes``): the catch-up below carries it silently on the connection that starts serving, measured on
        its opened wire where that wire has a size line. Crowded, it goes in its least form and that catch-up's own
        measure decides: a tail the opened wire cannot hold makes the candidate stale, and the next fit prices it
        with everything else. A sequential opening priced it in its fit (``fit_opening_held_notes``); nothing is
        stated for a candidate adoption is about to refuse, nor for an engine that declares no silent update."""
        from ouroboros.live_context_view import held_note_changes
        if (self.view._sequential_opening or not getattr(self.session, 'silent_context_updates', False)
                or self._outgrown() or self.catch_up() is False):
            return
        fitted = len(self.source)
        measure = None if self._serves_past_window() else (
            lambda rows: self._tail_wire(rows[fitted:])[1]['fit']['measurement'])
        await joined(asyncio.to_thread(held_note_changes, self.host, plan=self.view.plan, measure=measure,
                                       mandatory=measure is not None))

    def _retire(self):
        if self.task.done() or self._closing or self.work.cancel_requested:
            return
        # A healthy candidate dropped unadopted because an answer came after its seal spends its renewal's one such refit
        # (keyed to the renewal's number, so a renewal that ends without adoption leaves the next one its own): the next
        # ready candidate is adopted with today's catch-up. Without the bound an owner who answers sooner than a fit plus
        # an open never lets a call switch (Opus P2: 8 exchanges, 9 sockets): it limits spent fits and open sockets.
        tail = self.host.messages[len(self.source):] if self.ahead and hasattr(self, 'source') else ()
        unadopted = getattr(self.host, '_connection_view', None) is not getattr(self, 'view', None)
        healthy = (reader := getattr(self, 'reader', None)) is not None and not reader.task.done()  # a failed one is no refit
        if unadopted and healthy and any(map(self._refit_row, tail)) and not any(
                r.get('tool_calls') or r.get('role') == 'tool' for r in tail):
            self.host.state['answer_refit_spent'] = getattr(self.host, '_renewal_number', 0)
        self.work._cancel_once()

    async def retire(self):
        """Stop this lease and join its transport, leaving its ledger tail with the call owner."""
        self._retire()
        await joined(self._wire_retired.wait())

    async def close(self):
        self._retire()
        await joined(asyncio.gather(self.task, return_exceptions=True))

    def _end_before_serving(self):
        if self.host._serving_lease is self or self._wire_retired.is_set() or self.task.done():
            return
        if not self._closing and not self.work.cancel_requested:
            self._ended_opening = True
            self.work._cancel_once()
            if self.reader is not None:
                self.reader.task.cancel()
        if getattr(self, 'connection', {}).get('open_at') or (
                isinstance(self.session, JsonSession) and self.session.ws is not None):
            self._start_wire_close()  # an owned read or history join must not delay closing this socket

    def _start_wire_close(self):
        if self._wire_close is None:
            self._wire_close = asyncio.create_task(self.session.close())
        return self._wire_close

    async def _close_session(self):
        """Wake transport waiters before joining this lease's last spent receipts; a write failure stays observable."""
        ledger, key = self.host._connection_ledger, str(self.view.connection_number)
        try:
            await self._start_wire_close()
        finally:
            self._wire_retired.set()
            await asyncio.to_thread(ledger.flush, key)
        if key in ledger.failures:
            raise ledger.failures[key]

    async def _fit(self, credentials, *, rebound=False):
        from ouroboros.capability_breakage import _TOLD
        from ouroboros.observability import persist_physical_candidate
        from ouroboros.realtime_setup import session_candidate

        # Both credential trials start with the lease's capture, not the first trial's projected view.
        source = self._fit_source
        view = self.view = copy.copy(source)
        # Every fresh connection the call waits for (none serves meanwhile) prices my held notes in its own fit.
        view._sequential_opening = not self.ahead and not self.options.resume_handle
        if view._sequential_opening:
            from ouroboros.live_context_view import copy_held_note_state

            view.ctx = copy_held_note_state(source.ctx)
        else:
            view.ctx = copy.copy(source.ctx)
        view.messages, view.schemas = copy.deepcopy(self.source), copy.deepcopy(self.source_schemas)
        view.ctx.messages, view.tools = view.messages, source.tools.copy_for(view.ctx)
        view.ctx._actor_loaded_tool_names = set(source.ctx._actor_loaded_tool_names)
        setattr(view.ctx, _TOLD, copy.deepcopy(getattr(source.ctx, _TOLD, None)))

        def fit():
            with credentials.activate():
                return session_candidate(view, self.provider['session'], self.options, observation_fp=credentials.scope)
        # The heavy ordinary ladder runs off the media loop on a private context.
        self.session, self.request, evidence = await joined(asyncio.to_thread(fit))
        from ouroboros.context_images import fresh_call_images
        view._fitted_frame_rows = fresh_call_images(view.messages, owner_mode=view.plan.preferred_mode)
        view._context_session = self.session
        from ouroboros.live_context_view import held_source_digests
        view._opening_held = held_source_digests(view.messages)  # what an opening delivers of my held notes
        if self.options.resume_handle:
            incumbent = getattr(self.host, '_connection_view', None)
            view._opening_held = getattr(incumbent, '_opening_held', frozenset())
            previous = getattr(incumbent, '_context_session', None)
            if previous is not None and hasattr(previous, 'held_context_rows') and hasattr(self.session, 'held_context_rows'):
                self.session.held_context_rows = copy.deepcopy(previous.held_context_rows)
        self.host.timing_event('fit_done')
        self.connection['context_ready_at'] = time.time()
        self.host.timing.setdefault('context_ready_at', self.connection['context_ready_at'])
        view._physical_context = self.request.physical_context
        view._held_input = view._growth = 0
        view._history_at_receipt = view._history_estimate()
        view._serving_history_at_receipt = view._serving_history_estimate()
        view._meter_watermark = 0.0
        receipt = await joined(asyncio.to_thread(persist_physical_candidate, view.ctx.drive_root,
            task_id=view.ctx.task_id, attempt_id=f'call-{view.turn.spec.call_id}-{view.connection_number}' + ('-rebound' if rebound else ''),
            candidate=self.session.wire, candidate_facts=evidence))
        view.observe('host', canonical_json({'type': 'call.prepared', **evidence, 'manifest_ref': receipt['manifest_ref']}))
        view._view_session_factory, view._view_session_options = self.provider['session'], self.options
        view._prepared_view = evidence, receipt['manifest_ref']
        measured = evidence['fit']['measurement']  # the opening's own size and basis, sealed before any catch-up
        self.sealed_fit = (measured['raw_input_tokens'], measured['measurement_basis'])

    async def _adopt(self):
        from ouroboros.capability_breakage import adopt_told
        from ouroboros.live_context_view import adopt_held_note_state, record_session_view, withdraw_unsent_held_rows
        from ouroboros.realtime_setup import text_input_estimate, rows_for_engine
        host, view = self.host, self.view
        async with host._tools_lock:
            if self.ahead:
                from ouroboros.realtime_credentials import capture_session_credentials
                if capture_session_credentials(host.turn, self.provider).scope != self.credentials.scope:
                    raise RealtimeSetupError('prepared_stale', 'account changed while preparing')
            await self._state_held_notes()
            # The catch-up writes source rows of mine only while heard, unless a provider holds them already: the
            # serving one's record, or this candidate's own opening.
            await joined(asyncio.to_thread(withdraw_unsent_held_rows, host, view._opening_held))
            # An authored edit/revision to the fitted prefix needs a fresh fit;
            # append-only arrivals use the ordinary ordered context update lane.
            if host.messages[:len(self.source)] != self.source or host.schemas != self.source_schemas:
                raise RealtimeSetupError('prepared_stale', 'canonical prefix or tools changed while preparing')
            tail = copy.deepcopy(host.messages[len(self.source):])
            if any(self._refit_row(row) for row in tail):
                raise RealtimeSetupError('prepared_stale', 'a tool batch or an answer only a fit can carry arrived')
            evidence, manifest = view._prepared_view
            if tail:
                measured = self._catchup[1] if self.catch_up() is not None else await self._measure_tail(tail)
                if measured is None:
                    raise RealtimeSetupError('prepared_stale', 'new canonical rows need the ordinary ladder again')
                request, evidence = measured
                measured = evidence['fit']['measurement']
                capacity = measured['capacity_total_tokens']
                remaining = (capacity - measured['estimated_input_tokens'] - measured['response_reserve_tokens']
                             if capacity is not None else None)
                evidence['work_room'] = {**view._prepared_view[0]['work_room'], 'remaining_tokens': remaining}
                evidence['catchup_measurement_wire_sha256'] = evidence['wire_sha256']
                # The opened wire's own measurement stays paired with its hash (a fold's sent_fit reads this pair);
                # the combined estimate keeps its own catch-up hash.
                opening = view._prepared_view[0]
                evidence['wire_sha256'], evidence['opening_fit'] = opening['wire_sha256'], opening['fit']
                view._prepared_view = evidence, manifest
                view._physical_context = request.physical_context
                view._selected_raw_estimate = evidence['fit']['measurement']['raw_input_tokens']
                view._selected_text_estimate = text_input_estimate([*view.messages, *tail], view.schemas)
                view._density_input = 0  # the initial wire and catch-up are distinct text envelopes
                view.observe('host', canonical_json({'type': 'call.catchup', 'rows': tail, 'fit': evidence['fit']}))
            host.require_opening()  # last awaited history/measurement step before publishing the adopted view
            host.messages[:] = [*view.messages, *tail]
            if not self.options.resume_handle:
                from ouroboros.context_images import evict_stale_image_blocks
                evict_stale_image_blocks(host.messages, owner_mode=view.plan.preferred_mode, readable_only=True, reader_available=False)
            host.schemas[:] = view.schemas
            from ouroboros.tools.tool_discovery import bind_resident_schemas
            enabled = view.ctx._actor_loaded_tool_names
            host.ctx._actor_loaded_tool_names = bind_resident_schemas(host.tools, host.schemas)
            host.ctx._actor_loaded_tool_names.update(enabled)
            host._context_changed()
            view.messages, view.schemas = host.messages, host.schemas
            view._history_at_receipt = view._history_estimate()
            view._serving_history_at_receipt = view._serving_history_estimate()
            host._connection_view = view
            if host._prepared_successor is self:
                host._prepared_successor = None
            publish(host, view)
            adopt_told(host.ctx, view.ctx)  # the capability notices this connection's rows told
            if getattr(view, '_held_in_opening', False):
                adopt_held_note_state(host.ctx, view.ctx)
            record_session_view(host, evidence, manifest)
            self.host.timing_event('switched')
            self.connection['switched_at'] = time.time()
            if tail:
                host.require_opening()
                await self.session.send(ContextUpdate(tuple(rows_for_engine(tail, vision=host.model.vision, schemas=view.schemas)), respond=False))
                view._fitted_frame_rows.extend(tail)  # these pixels reached the new connection before consume
                self.caught_up = True
            if not self.options.resume_handle:
                host.tool_results_delivered(host.messages)
            if hasattr(self.session, 'before_answer_context'):
                from ouroboros.live_context_view import native_answer_rows

                self.session.before_answer_context = partial(native_answer_rows, view)

    async def _lifetime(self):
        _OPENING_ATTEMPT.set(None)  # the lease took its wait; its consumer's own openings need their own scope
        with ExitStack() as scope:
            # End can arrive from the gateway; a closing receipt belongs to the call's usage scope.
            scope.enter_context(self.host.hub.watch_opening_end(
                partial(self.work.loop.call_soon_threadsafe, self._end_before_serving, context=copy_context())))
            await self._owned_lifetime(scope)

    def _before_dispatch(self):
        from ouroboros.contracts.realtime import RealtimeControl
        from ouroboros.deadline_utils import task_deadline, seconds_until
        from ouroboros.model_wait import dispatch_deadline_remaining_sec

        self.host.require_opening()
        if dispatch_deadline_remaining_sec() == 0 or seconds_until(task_deadline(self.host.task)) == 0:
            raise RealtimeControl('deadline', 'ordinary task control ended the call')
        self.budget_wait.check_time()

    def _connect_boundary(self):
        self._before_dispatch()
        self.budget_wait.until = None  # a connection handed to the provider has no local accounting-wait cap

    async def _owned_lifetime(self, scope):
        from ouroboros.extension_registry_state import extension_work_scope
        from ouroboros.loop_model_call import _presend_context_fit
        from ouroboros.realtime_credentials import capture_session_credentials
        from ouroboros.realtime_setup import loaded_provider
        from ouroboros.response_limits import positive_limit, resolve_response_limit
        from ouroboros.usage_accounting import PhysicalAttemptPreconditionFailed
        host = self.host
        self.session = self.reader = None
        try:
            await host.check_opening(self.budget_wait)
            self.provider = loaded_provider(host.turn.provider)
            if self.provider['extension_generation'] != host.turn._generation:
                raise RealtimeSetupError('provider_changed', 'selected loaded generation changed; start a new call')
            scope.enter_context(extension_work_scope(self.provider, self.work))
            from ouroboros.capability_breakage import _TOLD
            from ouroboros.live_context_view import drain_exposure, withdraw_unsent_held_rows
            await drain_exposure(host)
            async with host._tools_lock:
                # Any opening carries only source rows heard now or delivered: a native resume's setup restates the
                # whole fitted history too (Gemini's archive), while it still counts only what its predecessor delivered.
                await joined(asyncio.to_thread(withdraw_unsent_held_rows, host))
                self.source_revision = host._history_version
                take = getattr(host, 'refit_snapshot', None)  # the structure this candidate is fitted from
                self.source_snapshot = take() if take is not None else None
                self.source, self.source_schemas = copy.deepcopy(host.messages), copy.deepcopy(host.schemas)
                source = self._fit_source = copy.copy(host)
                source._connection_owner, source._connection_view = host, None
                source.ctx = copy.copy(host.ctx)
                source.ctx._last_context_observation = copy.deepcopy(getattr(host.ctx, '_last_context_observation', None))
                source.ctx._actor_loaded_tool_names = set(getattr(host.ctx, '_actor_loaded_tool_names', ()))
                setattr(source.ctx, _TOLD, copy.deepcopy(getattr(host.ctx, _TOLD, None)))
                source.tools = host.tools.copy_for(source.ctx)
                host._connection_sequence += 1
                source.connection_number = host._connection_sequence
                source._connection_accounting = False
                source._connection_quote = None
                source._caption_dirty = False
                source._history_cached_version = -1
                self.connection = {'number': source.connection_number, 'prepared_ahead': self.ahead}
                host.timing['connections'].append(self.connection)
            limit = resolve_response_limit(host.ctx.drive_root, provider=host.turn.route.accounting_provider,
                model=host.turn.model, base_url=host.turn.route.endpoint, allow_fetch=False)
            bound = (positive_limit(limit.max_output_tokens) or None) if not limit.stale else None
            self.options = replace(self.options, model_output_bound_tokens=bound)
            credentials = capture_session_credentials(host.turn, self.provider)
            await self._fit(credentials)
            if self.ahead and not getattr(self.session, 'silent_context_updates', False):
                self.ready.set_result(None)
                self.result.set_result(None)
                return
            with _presend_context_fit() as admit:
                if not admit(self.request):
                    raise PhysicalAttemptPreconditionFailed('context_capacity')
                # A settings change while accounting waits belongs to the new opening, not the fitted account.
                await host.check_opening(self.budget_wait)
                latest = capture_session_credentials(host.turn, self.provider)
                if latest.scope != credentials.scope:
                    discarded, self.session = self.session, None
                    await joined(discarded.close())
                    credentials = latest
                    await self._fit(credentials, rebound=True)
                    if not admit(self.request):
                        raise PhysicalAttemptPreconditionFailed('context_capacity')
                    await host.check_opening(self.budget_wait)  # fresh after the final fit on the pinned account
                host.require_opening()
                view = self.view
                view._connection_quote = copy.deepcopy(host.quote)
                view._connection_accounting = True
                self.credentials = credentials
                # What the call keeps about its line (pictures and speech share this socket) rides every connection
                # of a seeing engine, its opening included. A blind engine and an adapter that knows no fenced
                # write keep their socket exactly as it was.
                if host.model.vision and hasattr(self.session, 'write_picture'):
                    self.session.line = getattr(host.state.get('attention'), 'uplink', None)
                from ouroboros.live_context_view import guard_opening_writes, opening_still_heard, queued_context_rows
                # Only an adapter that declares it asks again at its own writes is handed a source row of my held
                # notes that no provider holds; a method it inherits proves nothing. Another's stay owed
                # (``source_rows_wait``), and an opening that sealed one is fitted again without it.
                checked = getattr(self.session, 'checks_rows_at_write', False) is True
                host._rows_checked_at_write = checked
                if checked:
                    self.session._before_context_write = partial(queued_context_rows, view)
                await opening_still_heard(view)  # a link unheard during the fit or budget wait: fit again
                if checked:  # again inside an opening write that carries one
                    guard_opening_writes(view, self.session)
                self._before_dispatch()
                with credentials.activate(), before_provider_connect(self._connect_boundary):
                    try:
                        await self.session.open()
                    except ConnectionClosed as exc:
                        from ouroboros.realtime_session import transport_loss
                        if not self.ahead or transport_loss(exc):
                            raise
                        # A candidate's own close is its own ending, never a write failure the serving worker would
                        # take for the incumbent's: the engine's ordinary provider close, with its code and words.
                        rcvd = exc.rcvd
                        raise RealtimeSetupError('provider_closed', ' '.join(filter(None, (
                            str(rcvd.code) if rcvd else '', (rcvd.reason or '') if rcvd else ''))) or
                            'provider closed the prepared connection') from exc
                self.budget_wait.until = None  # adapters without the connector hook have now opened too
                self.connection['open_at'] = time.time()
                host.timing.setdefault('session_open_at', self.connection['open_at'])
                host.require_opening()
                if self.ahead:
                    host.timing_event('prepared_ready')
                    self.reader = WaitingReader(self)
                self.ready.set_result(self)
                if self.reader is not None:
                    await asyncio.wait([self.activate, self.reader.task], return_when=asyncio.FIRST_COMPLETED)
                    if self.reader.task.done():
                        await self.reader.task  # failure closes and settles immediately, even while waiting for quiet
                consume = await self.activate
                await host.check_opening()  # no unsent window applies to an already-open wire
                try:
                    await self._adopt()
                except (OSError, ConnectionClosed) as exc:
                    from ouroboros.realtime_session import transport_loss
                    if self.ahead and transport_loss(exc):
                        raise RealtimeSetupError('prepared_stale', 'prepared transport closed before handoff') from exc
                    raise
                host.require_opening()
                host._serving_lease = self
                token = CURRENT.set(view)
                try:
                    result = await consume(self.session)
                finally:
                    CURRENT.reset(token)
                    if host._serving_lease is self:
                        host._serving_lease = None
                self.result.set_result(result)
        except BaseException as exc:
            if (isinstance(exc, RealtimeSetupError) and exc.code == 'input_refused'
                    and getattr(self, 'sealed_fit', None) and not hasattr(exc, 'refused_fit')):
                exc.refused_fit = self.sealed_fit  # bound once, by the lease whose connection refused
            if isinstance(exc, RealtimeSetupError) and exc.code == 'context_capacity':
                exc.source_revision = getattr(self, 'source_revision', None)
                exc.source_snapshot = getattr(self, 'source_snapshot', None)
                exc.proposed_schemas = getattr(self, 'source_schemas', None)  # the refused proposal, compared by value
            for future in (self.ready, self.result):
                if not future.done():
                    if isinstance(exc, OpeningEnded) or self._ended_opening and isinstance(exc, asyncio.CancelledError):
                        future.set_result(None)
                    else:
                        future.set_exception(exc)
        finally:
            self._closing = True
            try:
                try:
                    if self.reader is not None:
                        await self.reader.stop()
                finally:
                    if self.session is not None:
                        await joined(self._close_session())
            finally:
                self._wire_retired.set()
                if hasattr(self, 'connection'):
                    self.connection['closed_at'] = time.time()
                if host._prepared_successor is self:
                    host._prepared_successor = None
                if hasattr(self, 'view'):
                    self.view._connection_accounting = False
                    self.view._connection_quote = None
                    if host._connection_view is self.view:
                        host._connection_accounting = False
                        host._connection_quote = None
                if host._caption_dirty:
                    async with host._tools_lock:  # never save a mailbox's seen/ACK state before its words join history
                        await joined(asyncio.to_thread(host.checkpoint, 'ready'))
                        host._caption_dirty = False
