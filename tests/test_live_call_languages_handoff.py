"""#4426: a call's recorded languages across acknowledgement failures and connection handoffs, over the real
host, the real OpenAI and Grok adapters and the loopback native wire. Shapes are the recorded ones of 28.11.2026
(probes/languages): OpenAI echoes the whole transcription object; xAI refuses with an error and a trailing echo."""
import asyncio
import json

import pytest

from tests._extension_loader_shared import _clear_loader_state  # noqa: F401
from tests._live_stack import stack
from tests._live_world import host_world as host_world


def short_bound(run, monkeypatch, seconds=.12):
    monkeypatch.setitem(run.call.take_languages.__func__.__globals__, 'LANGUAGE_ECHO_S', seconds)


def recognition_of(wire):
    first = wire.sent[0]['session']['audio']['input'].get('transcription') or {}
    return first.get('language', first.get('language_hint'))


@pytest.mark.parametrize('engine', ['openai', 'grok'])
def test_an_unanswered_language_update_switches_now_and_the_fresh_connection_holds_result_and_list(
        host_world, monkeypatch, engine):
    """The update was written and its echo never came: the adapter must hold what waits behind it, so only a fresh
    connection releases the call. It opens at once with the tool result in its history and the list in its setup."""
    async def scenario():
        async with stack(host_world, monkeypatch, engine) as run:
            short_bound(run, monkeypatch)
            old, swallowed = run.wire, []
            downstream = old.put
            def silence(event):
                if event.get('type') == 'session.updated':
                    swallowed.append(event)
                    return
                downstream(event)
            monkeypatch.setattr(old, 'put', silence)
            old.tool('missing-echo', 'set_call_languages', {'languages': ['de-DE']})
            await run.wait(lambda: run.host.connection_number >= 2 and run.call.connected.is_set(), timeout=20)
            await run.quiet()
            result = run.host.executed['missing-echo'][1][0]['content']
            assert swallowed and 'reconnects now' in result, result
            new = run.wire
            assert new is not old and recognition_of(new) == ('de' if engine == 'openai' else 'de-DE')
            assert 'reconnects now' in json.dumps(new.sent, ensure_ascii=False), 'the result rides the fresh fit'
            assert 'missing-echo' not in old.outputs  # never released onto the retired socket
            run.provider.script.append(('say', 'Synthetic answer on the fresh connection.'))
            await run.owner_says('Synthetic owner words after the switch.')
            await run.quiet()
            assert run.host.state['recognition'] == ('de-DE',) and not run.host.state.get('refit_after_answer')
        assert run.result[1]['execution_status'] == 'ok', run.result
    asyncio.run(scenario())


def test_a_language_request_expiring_before_its_write_is_never_sent_and_renews_as_today(host_world, monkeypatch):
    """Grok issues the call while its response is still open, so the request waits for the gate. When the bound expires
    first, nothing is ever written for it; the list goes to the ordinary renewal at the next pause."""
    async def scenario():
        async with stack(host_world, monkeypatch, 'grok') as run:
            short_bound(run, monkeypatch)
            old = run.wire
            old.begin()
            call = {'type': 'function_call', 'call_id': 'early-args', 'name': 'set_call_languages',
                    'arguments': json.dumps({'languages': ['de-DE']})}
            old.put({**call, 'type': 'response.function_call_arguments.done'})
            await run.wait(lambda: 'early-args' in run.host.executed, timeout=10)
            assert run.host.state.get('refit_after_answer')
            assert 'short reconnection at the next pause' in run.host.executed['early-args'][1][0]['content']
            old.complete(output=[call])
            await run.wait(lambda: run.host.connection_number >= 2 and run.call.connected.is_set(), timeout=20)
            await run.quiet()
            language_writes = [event for event in old.sent if event.get('type') == 'session.update'
                               and set(event.get('session', {})) == {'audio'}]
            assert language_writes == [], 'a withdrawn request is never sent later'
            assert recognition_of(run.wire) == 'de-DE'
    asyncio.run(scenario())


@pytest.mark.parametrize('case', ['wedged-in-time', 'wedged-expired', 'healthy-then-new'])
def test_a_preopen_failure_keeps_the_wait_only_for_the_same_language_handoff(host_world, monkeypatch, case):
    """Peers consumes a stale candidate on a connected line: only a healthy return ends the outstanding attempt."""
    import time
    from contextvars import ContextVar
    from types import SimpleNamespace

    from ouroboros import config, live_connections, live_context_view, live_usage
    from ouroboros.usage_ledger import UsageLockUnavailable
    from tests.test_live_stack_preparation import request

    healthy, expired = case == 'healthy-then-new', case == 'wedged-expired'
    clock = [0.0]
    budget, fit = live_usage.check_live_budget, live_connections.PreparedConnection._fit
    selected_probe = ContextVar('successor_probe', default=False)
    reads, retry_ahead, settlements, echoes = [], [], [], []
    monkeypatch.setattr(config, 'get_task_idle_timeout_sec', lambda: 1)
    monkeypatch.setattr(live_connections, 'time', SimpleNamespace(monotonic=lambda: clock[0], time=time.time))

    def contend(**kwargs):
        if selected_probe.get() and not reads:
            reads.append('busy')
            exc = UsageLockUnavailable('synthetic retryable busy read', reason='contention')
            exc.rollback_confirmed = True
            raise exc
        result = budget(**kwargs)
        if selected_probe.get():
            reads.append('fresh')
        return result

    async def fitted(lease, *args, **kwargs):
        await fit(lease, *args, **kwargs)
        if lease.view.connection_number == 3:
            retry_ahead.append(lease.ahead)
            clock[0] = 2.0 if expired or healthy else .5

    monkeypatch.setattr(live_usage, 'check_live_budget', contend)
    monkeypatch.setattr(live_connections.PreparedConnection, '_fit', fitted)

    async def scenario():
        async with stack(host_world, monkeypatch, 'grok') as run:
            first, call, host = run.wire, run.call, run.host
            check, settle = host.check_opening, call.check_preparation
            unheard, put = live_context_view.sealed_rows_unheard, first.put

            async def scoped_check(wait=None):
                token = selected_probe.set(wait is not None and host._connection_sequence == 2 and len(reads) < 2)
                try:
                    return await check(wait)
                finally:
                    selected_probe.reset(token)

            async def peer_settles():
                task = call.preparing
                if task is not None and task.done() and not task.cancelled() and (
                        getattr(task.exception(), 'code', None) == 'prepared_stale'):
                    assert not first.closed and not call.provider_closed
                    settlements.append(call.cannot_serve())
                return await settle()

            def unheard_on_candidate(owner, view):
                if view.connection_number == 2:
                    assert reads == ['busy', 'fresh']
                    return True  # a sealed but undelivered room row was withdrawn before the wire opened
                return unheard(owner, view)

            def swallow_echo(event):
                if event.get('type') == 'session.updated':
                    echoes.append(event)
                    return
                put(event)

            monkeypatch.setattr(host, 'check_opening', scoped_check)
            monkeypatch.setattr(call, 'check_preparation', peer_settles)
            monkeypatch.setattr(live_context_view, 'sealed_rows_unheard', unheard_on_candidate)
            short_bound(run, monkeypatch, seconds=.3)
            if healthy:
                await request(run)
                await run.wait(lambda: settlements and not call.renewing and call.preparing is None, 15)
                assert run.wire is first and not first.closed
                clock[0] = 2.0  # the first window is gone before a different renewal is requested
            monkeypatch.setattr(first, 'put', swallow_echo)
            first.tool('missing-echo', 'set_call_languages', {'languages': ['de-DE']})

            if expired:
                await asyncio.wait_for(asyncio.shield(run.running), 20)
            else:
                await run.wait(lambda: host.connection_number == 3 and call.connected.is_set(), 20)
                assert recognition_of(run.wire) == 'de-DE' and 'missing-echo' not in first.outputs

        assert settlements == [not healthy] and echoes and retry_ahead == [True]
        assert len(run.provider.connections) == (1 if expired else 2)
        assert all(wire.closed for wire in run.provider.connections)
        assert (run.result[1]['execution_status'], run.result[1]['reason_code']) == (
            ('infra_failed', 'accounting_wait_expired') if expired else ('ok', 'finished'))

    asyncio.run(scenario())


async def spin(flag):
    while not flag.is_set():
        await asyncio.sleep(.005)


def test_gemini_languages_recorded_while_a_native_resume_opens_wait_and_cost_no_reconnection(host_world, monkeypatch):
    """The language tool completes while Gemini is between connections (a loss covered by a handle). The engine's
    setup-only declaration still holds there: no renewal for the list, so only the resume opens (two setups, not
    three), and the tool says the list waits for a fresh connection."""
    import threading
    async def scenario():
        batch_started, release_tool = threading.Event(), threading.Event()
        opening, release_resume = threading.Event(), threading.Event()
        async with stack(host_world, monkeypatch, 'gemini') as run:
            real_batch, real_session = run.host.tool_batch, run.host.session
            async def hold_batch(calls):
                batch_started.set()
                await spin(release_tool)
                return await real_batch(calls)
            async def hold_resume(consume, options):
                if options.resume_handle:
                    opening.set()
                    await spin(release_resume)
                return await real_session(consume, options)
            monkeypatch.setattr(run.host, 'tool_batch', hold_batch)
            monkeypatch.setattr(run.host, 'session', hold_resume)
            old = run.wire
            try:
                old.tool('during-resume', 'set_call_languages', {'languages': ['de-DE']})
                await run.wait(batch_started.is_set, timeout=10)
                old.put({'sessionResumptionUpdate': {'resumable': True, 'newHandle': 'cover-tool'}})
                await run.wait(lambda: run.host.state.get('resume_handle') == 'cover-tool', timeout=10)
                await old.websocket.close(code=1012, reason='synthetic loss covered by a handle')
                await run.wait(opening.is_set, timeout=10)
                assert not run.call.connected.is_set()
                release_tool.set()
                await run.wait(lambda: 'during-resume' in run.host.executed, timeout=10)
                result = str(run.host.executed['during-resume'])
                assert not run.host.state.get('refit_after_answer')
                release_resume.set()
                await run.wait(lambda: len(run.provider.connections) >= 2 and run.call.connected.is_set(), timeout=10)
                await run.quiet()
                await asyncio.sleep(.3)
                await run.quiet()
                setups = [(w.sent[0]['setup']['sessionResumption'], w.sent[0]['setup']['inputAudioTranscription'])
                          for w in run.provider.connections if w.sent]
                assert 'only when it starts a fresh connection' in result, result
                assert setups == [({}, {}), ({'handle': 'cover-tool'}, {})], setups  # the resume keeps its setting
            finally:
                release_tool.set()
                release_resume.set()
    asyncio.run(scenario())


def refuse_language_once(old, engine, monkeypatch):
    """Answer the next language update with the recorded refusal (OpenAI: the field error; xAI: error + trailing echo)."""
    from tests.test_grok_realtime_events import REFUSED
    from tests.test_openai_realtime_transcription import REFUSED_FIELD
    downstream, done = old.put, []
    def refuse(event):
        if event.get('type') == 'session.updated' and not done:
            done.append(event)
            downstream(REFUSED_FIELD if engine == 'openai' else REFUSED)
            if engine == 'openai':
                return
        downstream(event)
    monkeypatch.setattr(old, 'put', refuse)


@pytest.mark.parametrize('outcome', ['refused', 'taken in place'])
@pytest.mark.parametrize('engine', ['openai', 'grok'])
def test_a_successor_prepared_before_a_list_change_is_refitted_with_the_newest_list(
        host_world, monkeypatch, engine, outcome):
    """A renewal for another reason captured the old options; the list changes before its history capture. Whether the
    in-place update was refused (a renewal is owed for the list) or taken (the serving connection already holds it),
    the old-list successor is discarded and the fresh fit carries the newest list (plain equality of promised options)."""
    import threading
    async def scenario():
        trigger, captured, permit = threading.Event(), threading.Event(), threading.Event()
        async with stack(host_world, monkeypatch, engine) as run:
            old, saved_prepare, renewal_due = run.wire, run.host.prepare_session, run.host.renewal_due
            async def delayed_prepare(options):
                captured.set()
                trigger.clear()
                await spin(permit)
                return await saved_prepare(options)
            monkeypatch.setattr(run.host, 'prepare_session', delayed_prepare)
            monkeypatch.setattr(run.host, 'renewal_due', lambda: trigger.is_set() or renewal_due())
            if outcome == 'refused':
                refuse_language_once(old, engine, monkeypatch)
            try:
                trigger.set()
                await run.wait(captured.is_set, timeout=10)
                old.tool('during-prepare', 'set_call_languages', {'languages': ['de-DE']})
                await run.wait(lambda: 'during-prepare' in run.host.executed, timeout=10)
                assert bool(run.host.state.get('refit_after_answer')) is (outcome == 'refused')
                permit.set()
                await run.wait(lambda: run.host.connection_number >= 2 and run.call.connected.is_set(), timeout=15)
                await run.quiet()
                assert recognition_of(run.wire) == ('de' if engine == 'openai' else 'de-DE')
                assert run.host.state['recognition'] == ('de-DE',) and not run.host.state.get('refit_after_answer')
            finally:
                trigger.clear()
                permit.set()
    asyncio.run(scenario())


@pytest.mark.parametrize('engine', ['openai', 'grok'])
def test_the_fake_wire_keeps_its_records_and_answers_in_the_recorded_dialects(engine):
    """A later update must not rewrite an earlier request or echo; echoes follow the recorded dialects."""
    from collections import deque
    from tests._live_stack_wire import NativeWire
    async def scenario():
        wire = NativeWire(engine, 1, deque())
        first = {'model': 'gpt-4o-transcribe', 'language': 'de'} if engine == 'openai' else {'language_hint': 'de'}
        start = {'type': 'session.update', 'session': {'audio': {'input': {'transcription': first}}}}
        await wire.send(json.dumps(start))
        first_echo = await wire.events.get()
        snapshot = json.dumps([wire.sent[0], first_echo], sort_keys=True)
        cleared = {'model': 'gpt-4o-transcribe'} if engine == 'openai' else {'language_hint': None}
        await wire.send(json.dumps({'type': 'session.update', 'session': {'audio': {'input': {'transcription': cleared}}}}))
        second_echo = await wire.events.get()
        assert json.dumps([wire.sent[0], first_echo], sort_keys=True) == snapshot
        echoed = second_echo['session']['audio']['input']['transcription']
        assert echoed == ({'model': 'gpt-4o-transcribe', 'language': None, 'prompt': None} if engine == 'openai' else {})
    asyncio.run(scenario())


@pytest.mark.parametrize('order', ['as scheduled', 'peers between the calls', 'an offer between the calls',
                                   'mail between the calls'])
@pytest.mark.parametrize('engine', ['openai', 'grok'])
def test_a_second_language_call_while_the_switch_is_armed_says_the_call_reconnects_now(
        host_world, monkeypatch, engine, order):
    """One batch, two language calls; the first is written and never answered, so the call switches now. The second
    meets the pending update: it too says the call reconnects now, owes no later renewal, and its list is the one the
    fresh connection starts with (one switch, no successor prepared with the first list). The gated order holds the
    second call until the peer loop has run whole passes with the switch armed (the hosted Windows order of 28.11),
    alone or with a pending host fact or typed room mail arriving there: each reader of the armed switch waits too."""
    import ouroboros.live_tool_lane as lane
    async def scenario():
        async with stack(host_world, monkeypatch, engine) as run:
            short_bound(run, monkeypatch, .08)
            passes, track, dispatch = [], run.call.track_offer_wait, lane._dispatch_refusal
            monkeypatch.setattr(run.call, 'track_offer_wait', lambda: (passes.append(1), track())[1])
            gated = []
            async def peers_first(host):
                if order != 'as scheduled' and host.state.get('refit') and not gated:
                    gated.append(order)
                    if order == 'an offer between the calls':
                        await run.call.offer_fact('Synthetic fact offered while the switch is armed.')
                    elif order == 'mail between the calls':
                        row = {'role': 'user', 'content': 'Synthetic room mail while the switch is armed.'}
                        await run.host.observe_context(row)
                        await run.call.context_update([row], request=True)
                    seen = len(passes)
                    await run.wait(lambda: len(passes) >= seen + 3, timeout=10)  # a whole pass began and ended
                return await dispatch(host)
            monkeypatch.setattr(lane, '_dispatch_refusal', peers_first)
            old = run.wire
            downstream = old.put
            monkeypatch.setattr(old, 'put', lambda event: None if event.get('type') == 'session.updated' else downstream(event))
            old.begin()
            old.complete(output=[
                {'type': 'function_call', 'call_id': 'lang-a', 'name': 'set_call_languages',
                 'arguments': json.dumps({'languages': ['fr-FR']})},
                {'type': 'function_call', 'call_id': 'lang-b', 'name': 'set_call_languages',
                 'arguments': json.dumps({'languages': ['de-DE']})}])
            await run.wait(lambda: run.host.connection_number >= 2 and run.call.connected.is_set(), timeout=20)
            await run.quiet()
            first, second = (run.host.executed[cid][1][0]['content'] for cid in ('lang-a', 'lang-b'))
            assert 'reconnects now' in first and 'reconnects now' in second, (first, second)
            assert 'next pause' not in second and not run.host.state.get('refit_after_answer')
            assert gated == ([] if order == 'as scheduled' else [order]), 'the gate engaged'
            assert len(run.provider.connections) == 2, [recognition_of(w) if w.sent else None
                                                        for w in run.provider.connections]
            assert recognition_of(run.wire) == ('de' if engine == 'openai' else 'de-DE')
            assert run.host.state['recognition'] == ('de-DE',)
        assert run.result[1]['execution_status'] == 'ok', run.result
    asyncio.run(scenario())
