"""Overlapping fresh sessions over the real gateway, host, driver and native adapters."""
import asyncio
import json

import pytest

from tests._extension_loader_shared import _clear_loader_state  # noqa: F401
from tests._live_stack import Stack, stack
from tests._live_stack_page import Page
from tests._live_stack_wire import NativeWire
from tests._live_world import host_world as host_world
from tests._cases import chosen_rows

ROUTES = [('openai', False), ('grok', False), ('gemini', False), ('gemini', True)]


async def request(run):
    async def renew():
        run.call.request_renewal()
    await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(renew(), run.call.writer.get_loop()))


@pytest.mark.parametrize('engine,thinking', chosen_rows(ROUTES, 0, 1, 3))
def test_successor_opens_while_owner_speaks_and_catches_up_before_answer(host_world, monkeypatch, engine, thinking):
    async def scenario():
        entered, release = asyncio.Event(), asyncio.Event()
        original = NativeWire.send
        async def gate(wire, raw):
            event = json.loads(raw)
            if wire.number == 2 and ('setup' in event or event.get('type') == 'session.update'):
                entered.set()
                await release.wait()
            return await original(wire, raw)
        monkeypatch.setattr(NativeWire, 'send', gate)
        async with stack(host_world, monkeypatch, engine, thinking=thinking) as run:
            old = run.wire
            old.input_start('overlap-owner')
            await run.wait(lambda: run.call.input_open)
            await request(run)
            await asyncio.wait_for(entered.wait(), 15)
            assert run.host.connection_number == 1, 'preparation may not publish the next fit or connection'
            count = len(old.audio)
            await run.wait(lambda: len(old.audio) > count + 960)
            assert not run.wire.audio and not run.wire.spoken, 'prepared socket receives no media or response'
            # Both a caption and a host fact arrive AFTER the successor's sealed setup.
            run.page.share(True, 'screen')
            await run.wait(lambda: any('started showing the screen' in str(r) for r in run.host.messages))
            run.provider.script.append(('say', 'Answer on the still-serving connection.'))
            old.input_end('overlap-owner', 'Owner words during successor setup.')
            await run.wait(lambda: any('Owner words during successor setup.' in str(r) for r in run.host.messages))
            release.set()
            # The answer on the serving connection came after the successor's seal: an engine whose live updates cannot
            # carry the model's own words refits once more so that answer is in its setup (E3), else it is caught up.
            switched = 3 if engine == 'gemini' else 2
            await run.wait(lambda: run.host.connection_number == switched and run.call.connected.is_set())
            await run.wait(lambda: bool(run.wire.spoken))
            await run.quiet()
            new = run.wire
            await run.wait(lambda: old.closed)
            assert len(run.provider.connections) == switched
            evidence = run.host._prepared_view[0]
            fit = evidence['fit']['measurement']
            assert evidence['work_room']['remaining_tokens'] == (fit['capacity_total_tokens']
                - fit['estimated_input_tokens'] - fit['response_reserve_tokens'])
            assert any('Owner words during successor setup.' in str(v) for v in new.sent)
            assert sum('started showing the screen' in json.dumps(v) for v in new.sent) == 1
            assert len([s for w in run.provider.connections for s in w.spoken if s == 'Synthetic greeting heard.']) == 1
            assert sum('Owner words during successor setup.' in str(r) for r in run.transcript()) == 1
            run.host.wire.flush()
            facts = [json.loads(r['raw']) for r in run.journal() if r['direction'] == 'host']
            timing = next(f for f in facts if f.get('type') == 'call.timing' and f.get('first_audio_at'))
            assert timing['fit_done_at'] <= timing['prepared_ready_at'] <= timing['switched_at'] <= timing['first_audio_at']
            # No setup starts in the switching gap: it finished before the quiet handoff.
            assert timing['prepared_ready_at'] <= timing['quiet_at'] <= timing['switched_at']
        assert run.result[1]['execution_status'] == 'ok', run.result
        assert all(w.closed for w in run.provider.connections)
    asyncio.run(scenario())


class ExactPage(Page):
    """A 24 kHz microphone whose every 20 ms frame is distinct, so a 24 kHz engine's wire compares byte for byte.
    It never pauses, as frames already in flight do not: what the hub is handed while a connection changes is
    the subject here, not the page's own capture rule."""

    def __init__(self):
        super().__init__(24000)
        self.recording = True

    def capturing(self):
        return self.recording

    def microphone(self):
        return (self.seq % 60000 + 1).to_bytes(2, 'little') * self.chunk


@pytest.mark.parametrize('engine', ['openai', 'grok'])
def test_accepted_microphone_bytes_cross_a_prepared_handoff_exactly(host_world, monkeypatch, engine):
    """Host, driver, gateway and native adapter over a loopback wire; the page and the provider are Python doubles.
    Both engines take 24 kHz PCM, so every accepted sample must be on one provider socket, in order: the old one,
    or its successor once that declared Ready."""
    run = handed_over_microphone(host_world, monkeypatch, engine)
    assert run.result[1]['execution_status'] == 'ok', run.result


@pytest.mark.parametrize('engine', ['openai'])
def test_a_microphone_chunk_lost_mid_stream_fails_the_handoff_comparison(host_world, monkeypatch, engine):
    """The loss direction of the comparison above: one mixed chunk written to no socket keeps the streams unequal."""
    with pytest.raises(AssertionError, match='accepted bytes reached a provider socket'):
        handed_over_microphone(host_world, monkeypatch, engine, drop_one=True, settle_s=20)


def handed_over_microphone(host_world, monkeypatch, engine, *, drop_one=False, settle_s=120):
    from ouroboros.call_peers import LiveCallHub
    from ouroboros.live_connections import PreparedConnection
    from tests import _live_stack
    accepted, dropped = bytearray(), []
    receive, adopt, mix = LiveCallHub.receive_audio, PreparedConnection._adopt, LiveCallHub._mix

    def accepting(hub, peer_id, frame):
        taken = receive(hub, peer_id, frame)
        if taken:
            accepted.extend(frame.pcm)
        return taken

    def mixing(hub):
        out = mix(hub)
        if drop_one and out is not None and not dropped and len(accepted) > 9600 * 2:
            dropped.append(out)  # a product-side loss: one taken chunk written to no socket
            return None
        return out

    def buffered(hub):
        with hub._condition:
            return sum(len(track.samples) for peer in hub._audio_peers() for track in peer.tracks.values())

    async def adopt_behind_a_backlog(lease):
        if lease.ahead:  # more than one mixed chunk waits in the hub when the successor is adopted
            async def backlog():
                while buffered(lease.host.hub) < 3 * 480:
                    await asyncio.sleep(.005)
            await asyncio.wait_for(backlog(), 60)
        return await adopt(lease)

    monkeypatch.setattr(LiveCallHub, 'receive_audio', accepting)
    monkeypatch.setattr(LiveCallHub, '_mix', mixing)
    monkeypatch.setattr(PreparedConnection, '_adopt', adopt_behind_a_backlog)
    monkeypatch.setattr(_live_stack, 'Page', ExactPage)
    held = {}

    async def scenario():
        async with stack(host_world, monkeypatch, engine) as run:
            held['run'] = run
            first = run.wire
            await run.wait(lambda: len(first.audio) >= 9600)
            await request(run)
            await run.wait(lambda: run.host.connection_number == 2 and run.call.connected.is_set())
            second = run.wire
            await run.wait(lambda: len(second.audio) >= 9600)
            run.page.recording = False
            delivered = lambda: bytes(first.audio) + bytes(second.audio)
            # A frame the gateway retained under backpressure, or one still queued from the page, is accepted after any
            # tail the test could name: compare the whole stream, which a lost chunk keeps unequal forever.
            try:
                await run.wait(lambda: delivered() == bytes(accepted), timeout=settle_s)
            except AssertionError:
                raise AssertionError(f'{len(delivered())} of {len(accepted)} accepted bytes reached a provider socket') from None
            assert first is not second and len(run.provider.connections) == 2
            assert run.host.hub.input_audio_evidence()['dropped_samples'] == 0
            assert not any('may not have been heard' in str(row) for row in run.host.messages)
    asyncio.run(scenario())
    return held['run']


def test_owner_says_stays_on_the_serving_socket_when_a_successor_is_accepted(tmp_path):
    """The call serves its first socket until it is quiet, so an utterance that began there ends there, although
    `Stack.wire` (the latest accepted socket) names the prepared successor by the time the owner's audio arrives."""
    from types import SimpleNamespace

    class Wire:
        def __init__(self, number):
            self.number, self.audio, self.received, self.calls = number, bytearray(), [], []

        def input_start(self, item):
            self.calls.append(('start', item))

        def input_end(self, item, text):
            self.calls.append(('end', item, text))

    async def scenario():
        run = Stack(SimpleNamespace(env=SimpleNamespace(drive_root=tmp_path)), 'grok')
        serving, successor = Wire(1), Wire(2)
        run.provider.connections.append(serving)
        loop, started, ended = asyncio.get_running_loop(), serving.input_start, serving.input_end

        def owner_starts(item):
            started(item)
            loop.call_later(.02, run.provider.connections.append, successor)  # the renewal's successor is accepted first,
            loop.call_later(.1, serving.audio.extend, bytes(960))             # then the late audio reaches the serving socket

        def owner_ends(item, text):
            ended(item, text)
            run.page.controls.append({'text': text, 'final': True})

        serving.input_start, serving.input_end = owner_starts, owner_ends
        await asyncio.wait_for(run.owner_says('Words while a successor is prepared.'), 10)
        assert run.wire is successor, 'the successor was accepted during the utterance'
        assert serving.calls == [('start', 'owner-0'), ('end', 'owner-0', 'Words while a successor is prepared.')]
        assert successor.calls == [], 'the prepared successor serves nothing yet'
    asyncio.run(scenario())


@pytest.mark.parametrize('engine,thinking', chosen_rows(ROUTES, 0, 1, 3))
def test_a_failed_preparation_leaves_the_incumbent_serving_and_opens_nothing_more(host_world, monkeypatch, engine, thinking):
    """The candidate's own setup is closed by its engine while the incumbent serves: the candidate is settled, the
    incumbent answers on, and nothing else opens until something changes (no sequential fallback on a live socket)."""
    async def scenario():
        original = NativeWire.send
        async def fail_second(wire, raw):
            if wire.number == 2:
                await wire.websocket.close(code=1012, reason='synthetic setup restart')
                return
            return await original(wire, raw)
        monkeypatch.setattr(NativeWire, 'send', fail_second)
        async with stack(host_world, monkeypatch, engine, thinking=thinking) as run:
            first = run.wire
            await request(run)
            await run.wait(lambda: len(run.provider.connections) == 2 and run.call.preparing is None
                           and not run.call.renewing)
            await run.quiet()
            run.provider.script.append(('say', 'Conversation after failed preparation.'))
            before = len(first.audio)  # the incumbent's wire (run.wire names the failed candidate's)
            first.input_start('owner-after-failed-preparation')
            await run.wait(lambda: len(first.audio) >= before + 960)
            first.input_end('owner-after-failed-preparation', 'Owner still here after setup restart.')
            await run.wait(lambda: 'Conversation after failed preparation.' in first.spoken)
            await run.quiet()
            assert len(run.provider.connections) == 2 and run.host.connection_number == 1 and run.call.session is not None
            assert sum(s == 'Synthetic greeting heard.' for w in run.provider.connections for s in w.spoken) == 1
        assert run.result[1]['execution_status'] == 'ok', run.result
        assert all(w.closed for w in run.provider.connections)
    asyncio.run(scenario())


@pytest.mark.parametrize('boundary', ['connector_settings', 'connector_deadline', 'post_open_read'])
def test_owner_end_withdraws_sequential_replacement_before_adoption(host_world, monkeypatch, boundary):
    """End beats the final native settings read and also closes an already-open wire while a probe is still owned."""
    from contextvars import ContextVar
    from threading import Event
    from types import SimpleNamespace
    import time

    from ouroboros import config, live_connections, live_conversation, live_usage
    from ouroboros.extension_plugin_api import PluginAPIImpl
    from ouroboros.live_connections import PreparedConnection
    from ouroboros.usage_ledger import UsageLockUnavailable

    fit, check = PreparedConnection._fit, live_conversation.ConversationHost.check
    settings, budget = PluginAPIImpl.get_settings, live_usage.check_live_budget
    tagged, entered, unlock = ContextVar('replacement-check', default=False), Event(), Event()
    second, receives = [], []
    clock, busy = [0.0], []
    if boundary == 'connector_deadline':
        monkeypatch.setattr(config, 'get_task_idle_timeout_sec', lambda: 1)
        monkeypatch.setattr(live_connections, 'time', SimpleNamespace(monotonic=lambda: clock[0], time=time.time))

    async def fitted(lease, *args, **kwargs):
        await fit(lease, *args, **kwargs)
        if lease.view.connection_number == 2:
            second.append(lease)
            assert not lease.ahead
            receive = lease.session.receive

            async def receiving():
                receives.append(True)
                return await receive()
            lease.session.receive = receiving

    def read_settings(api, keys):
        values = settings(api, keys)
        if (boundary != 'post_open_read' and second and list(keys) == ['XAI_API_KEY']
                and asyncio.current_task() is second[-1].task and not entered.is_set()):
            if boundary == 'connector_deadline':
                assert busy == [True]
                clock[0] = 2.0  # the adapter's final settings read crossed the existing wait window
            else:
                hub = second[-1].host.hub
                hub.receive_control(hub.peers()[0].peer_id, {'type': 'bye', 'reason': 'owner_end'})
            entered.set()
        return values

    async def checked(host):
        if (boundary == 'connector_settings' or not second or asyncio.current_task() is not second[-1].task
                or (boundary == 'post_open_read' and ('open_at' not in second[-1].connection
                                                      or not second[-1].activate.done()))):
            return await check(host)
        token = tagged.set(True)
        try:
            return await check(host)
        finally:
            tagged.reset(token)

    def held_read(**kwargs):
        if tagged.get():
            if boundary == 'post_open_read':
                entered.set()
                assert unlock.wait(25), 'test did not release its own read'
            elif not busy:
                busy.append(True)
                refusal = UsageLockUnavailable('synthetic proved contention before the replacement', reason='contention')
                refusal.rollback_confirmed = True
                raise refusal
        return budget(**kwargs)

    monkeypatch.setattr(PreparedConnection, '_fit', fitted)
    monkeypatch.setattr(PluginAPIImpl, 'get_settings', read_settings)
    monkeypatch.setattr(live_conversation.ConversationHost, 'check', checked)
    monkeypatch.setattr(live_usage, 'check_live_budget', held_read)

    async def scenario():
        async with stack(host_world, monkeypatch, 'grok') as run:
            await run.wire.websocket.close(code=1012, reason='synthetic service restart')
            try:
                assert await asyncio.to_thread(entered.wait, 25), 'did not reach the selected admission phase'
                if boundary == 'post_open_read':
                    wire = run.wire
                    assert wire.number == 2 and not wire.closed
                    run.page.end()
                    await asyncio.wait_for(wire.websocket.wait_closed(), 10)
                    assert not run.running.done(), 'the wire closed, but this read is still owned'
                elif boundary == 'connector_deadline':
                    await asyncio.wait_for(asyncio.shield(run.running), 25)
            finally:
                unlock.set()
        assert len(run.provider.connections) == (2 if boundary == 'post_open_read' else 1)
        assert run.host.connection_number == 1 and not receives
        assert 'switched_at' not in second[0].connection and all(t.done() for t in run.host._connection_tasks)
        assert (run.result[1]['execution_status'], run.result[1]['reason_code']) == (
            ('infra_failed', 'accounting_wait_expired') if boundary == 'connector_deadline' else ('ok', 'finished'))
        assert all(wire.closed for wire in run.provider.connections)

    asyncio.run(scenario())


@pytest.mark.parametrize('ending', ['owner_end', 'owner_stop', 'panic', 'budget_exhausted'])
@pytest.mark.parametrize('engine,thinking', chosen_rows(ROUTES, 0, 2))
def test_owner_end_joins_preparation_and_closes_both_sockets(host_world, monkeypatch, engine, thinking, ending):
    async def scenario():
        entered = asyncio.Event()
        original = NativeWire.send
        async def block_second(wire, raw):
            if wire.number == 2:
                entered.set()
                await wire.websocket.wait_closed()
                return
            return await original(wire, raw)
        monkeypatch.setattr(NativeWire, 'send', block_second)
        async with stack(host_world, monkeypatch, engine, thinking=thinking) as run:
            await request(run)
            await asyncio.wait_for(entered.wait(), 15)
            if ending == 'owner_end':
                run.page.end()
            elif ending == 'budget_exhausted':
                from ouroboros import live_usage
                from ouroboros.usage_accounting import BudgetExceeded
                def exhausted(**kwargs):
                    raise BudgetExceeded('Synthetic exhausted shared budget')
                monkeypatch.setattr(live_usage, 'check_live_budget', exhausted)
            else:
                monkeypatch.setattr(run.host.ctx.model_wait_context, 'control_reason', lambda **kwargs: ending)
            await asyncio.wait_for(asyncio.shield(run.running), 15)
        if ending == 'owner_end':
            assert run.result[1]['execution_status'] == 'ok', run.result
        else:
            assert run.result[1]['reason_code'] == ending, run.result
        assert all(w.closed for w in run.provider.connections)
        assert all(t.done() for t in run.host._connection_tasks)
    asyncio.run(scenario())


@pytest.mark.parametrize('engine,thinking', chosen_rows(ROUTES, 0, 3))
@pytest.mark.parametrize('mail', [False, True])
def test_catchup_does_not_offer_its_own_speech_but_pending_mail_is_answered(host_world, monkeypatch, engine, thinking, mail):
    async def scenario():
        entered, release = asyncio.Event(), asyncio.Event()
        original = NativeWire.send
        async def gate(wire, raw):
            if wire.number == 2 and not entered.is_set():
                entered.set()
                await release.wait()
            return await original(wire, raw)
        monkeypatch.setattr(NativeWire, 'send', gate)
        async with stack(host_world, monkeypatch, engine, thinking=thinking) as run:
            old = run.wire
            old.input_start('owner-before-handoff')
            await run.wait(lambda: run.call.input_open)
            await request(run)
            await asyncio.wait_for(entered.wait(), 15)
            run.provider.script.append(('say', 'The old connection already answered the owner.'))
            old.input_end('owner-before-handoff', 'A question already answered before the handoff.')
            await run.wait(lambda: any('The old connection already answered the owner.' in str(r) for r in run.host.messages))
            if mail:
                run.mail.put({'text': 'New typed room request during preparation.', 'msg_id': 'during-prep'})
                await run.wait(lambda: any('New typed room request during preparation.' in str(r) for r in run.host.messages))
                run.provider.script.append(('say', 'Answer to the new room request.'))
            release.set()
            # On an engine whose live updates cannot carry the model's own words the answer written after the seal
            # makes the successor stale and a fresh fit carries it (E3): the call switches to the third connection.
            expected = 3 if engine == 'gemini' else 2  # the held answer lands after the gated candidate's seal
            await run.wait(lambda: run.host.connection_number == expected and run.call.connected.is_set())
            # The call switches to the new connection before it writes the catch-up frame, and the provider reads
            # that frame on another loop: wait for it before judging speech, so a slow loop is no false red, a missing
            # frame still fails, and a turn the frame wrongly offered has started before the checks below.
            await run.wait(lambda: any('A question already answered before the handoff.' in str(v) for v in run.wire.sent))
            await run.quiet()
            if mail:
                await run.wait(lambda: 'Answer to the new room request.' in run.wire.spoken)
                await run.quiet()
                assert run.wire.spoken == ['Answer to the new room request.']
            else:
                assert not run.wire.spoken, 'catching up our own answered conversation never offers another turn'
            # The fixed schedule is over: no switch after the expected one (E3REV2 Astra 3.3).
            assert (run.host.connection_number, len(run.provider.connections)) == (expected, expected), (
                run.host.connection_number, len(run.provider.connections))
        assert run.result[1]['execution_status'] == 'ok', run.result
    asyncio.run(scenario())


@pytest.mark.parametrize('engine,thinking', chosen_rows(ROUTES, 0, 1, 3))
def test_prepared_socket_lost_before_catchup_leaves_the_incumbent_with_the_words(host_world, monkeypatch, engine, thinking):
    async def scenario():
        async with stack(host_world, monkeypatch, engine, thinking=thinking) as run:
            old = run.wire
            old.input_start('held-owner')
            await run.wait(lambda: run.call.input_open)
            await request(run)
            await run.wait(lambda: run.call.preparing.done())
            await run.wire.websocket.close(code=1012, reason='synthetic prepared transport loss')
            run.provider.script.append(('say', 'Answer before the prepared socket failed.'))
            old.input_end('held-owner', 'Exact words arriving after the prepared fit.')
            await run.wait(lambda: 'Answer before the prepared socket failed.' in old.spoken)
            await run.quiet()
            assert run.host.connection_number == 1 and len(run.provider.connections) == 2, 'the live incumbent kept serving'
            # The caption's row reaches the dialogue store on its own writer, after the answer: wait for it to exist,
            # then require exactly one (neither lost nor doubled).
            words = lambda: sum('Exact words arriving after the prepared fit.' in str(r) for r in run.transcript())
            await run.wait(lambda: words() >= 1)
            assert words() == 1
        assert run.result[1]['execution_status'] == 'ok', run.result
    asyncio.run(scenario())


@pytest.mark.parametrize('thinking', [False, True])
def test_native_resume_after_a_prepared_handoff_still_waits_for_close(host_world, monkeypatch, thinking):
    import threading
    async def scenario():
        async with stack(host_world, monkeypatch, 'gemini', thinking=thinking) as run:
            await request(run)
            await run.wait(lambda: run.host.connection_number == 2)
            await run.quiet()
            native = run.call.session
            close = native.close
            closing, release = threading.Event(), threading.Event()
            async def slow_close():
                closing.set()
                await asyncio.to_thread(release.wait)
                await close()
            monkeypatch.setattr(native, 'close', slow_close)
            try:
                run.wire.put({'sessionResumptionUpdate': {'resumable': True, 'newHandle': 'resume-after-preparation'}})
                await run.wait(lambda: run.host.state.get('resume_handle') == 'resume-after-preparation')
                run.wire.put({'goAway': {'timeLeft': '30s'}})
                await run.wait(closing.is_set)
                assert len(run.provider.connections) == 2, 'a native resume must not overlap its old connection'
            finally:
                release.set()
            await run.wait(lambda: run.host.connection_number == 3)
            await run.quiet()
            assert run.wire.sent[0]['setup']['sessionResumption'] == {'handle': 'resume-after-preparation'}
            assert not run.host.timing['connections'][-1]['prepared_ahead']
    asyncio.run(scenario())


@pytest.mark.parametrize('engine,row', [('gemini', 'answer'), ('gemini', 'owner'), ('gemini', 'host-fact'),
                                        ('openai', 'answer'), ('grok', 'answer')])
def test_an_answer_written_after_the_seal_reaches_the_successor_as_the_models_words(host_world, monkeypatch, engine, row):
    """Paid run EM3 (E3): a spoken answer becomes a row only after it was heard, so a successor sealed before it got the
    answer only as a catch-up. Gemini's live update is one user-role text, so the engine read its own answer as the
    person's words and answered the question again. On an engine whose updates cannot carry the model's role the
    candidate is stale and a fresh fit holds the answer in its archive as the model's words; owner and host-fact rows
    still take the one catch-up as theirs, and engines with native assistant items catch the answer up as before.
    Rows are written as the driver writes them (a spoken answer and the owner's own words with heard=False).

    #4835: the candidate is the renewal's first preparation, finished, ready and sealed before the row is written; the
    switch adopts that very lease (or, for the answer on Gemini, refuses it); and the catch-up counts once the successor
    itself read it, checked again after the stack drained so that no late second copy hides."""
    import threading
    marker = 'E3-ANSWER-AFTER-THE-SEAL'
    refits = engine == 'gemini' and row == 'answer'

    def delivered(run):
        """What the successors read of the row: while the call serves, and again once every wire is closed."""
        wanted = {'answer': 'assistant', 'owner': 'user', 'host-fact': 'user'}[row]
        updates = [r for wire in run.provider.connections[1:] for r in _update_records(wire) if marker in str(r)]
        if refits:
            archive = [r for r in _archive_records(run.provider.connections[-1]) if marker in str(r.get('content'))]
            assert [(r['role'], r['content']) for r in archive] == [('assistant', marker)], archive
            assert not updates, 'no candidate got the answer as a user-role update'
        elif engine == 'gemini':  # one silent catch-up: the complete record, its label and its outer user turn
            from ouroboros.contracts.realtime import canonical_json
            openings = [w.number for w in run.provider.connections[1:]
                        for e in w.sent if 'setup' in e and marker in json.dumps(e)]
            assert not openings, f'the setup of connection {openings} holds the row: fitted after it, not caught up'
            content = marker if row == 'owner' else '[Host fact; not owner words]\n' + marker
            text = 'Host context update; preserve each original role and trust boundary:\n' + canonical_json(
                [{'content': content, 'role': 'user'}])
            frames = [e for w in run.provider.connections[1:] for e in w.sent if marker in json.dumps(e) and 'setup' not in e]
            assert frames == [{'clientContent': {'turns': [{'role': 'user', 'parts': [{'text': text}]}],
                                                 'turnComplete': False}}], frames
        else:
            native = [r for r in updates if r.get('role') == wanted]
            assert len(native) == 1 and len(updates) == 1, updates  # caught up natively once, in its own role

    async def exercise():
        async with stack(host_world, monkeypatch, engine) as run:
            quiet, allow = run.call.quiet, threading.Event()
            monkeypatch.setattr(run.call, 'quiet', lambda: allow.is_set() and quiet())
            try:
                def renew():  # the request's own preparation, read in the very step that asked for it
                    assert run.call.preparing is None, 'a preparation was already running before the request'
                    run.call.request_renewal()
                    return run.call.preparing
                first = await _on_call_loop(run, renew)
                assert first is not None, 'the renewal started no preparation'
                await run.wait(first.done, 45)
                lease = await _on_call_loop(run, lambda: _ready_lease(first))
                assert lease.connection['number'] == 2, lease.connection
                assert marker not in json.dumps(lease.source, default=str), 'the row was written before the seal'

                async def written():
                    if row == 'host-fact':
                        await run.host.record_fact(marker)
                    else:  # the driver's own writer of a finished caption
                        await run.call.rows.put(dict(speaker='ouroboros' if row == 'answer' else 'owner', text=marker,
                                                     item_id='e3-item', heard=False, played_ms=1000, completed=True))
                await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(written(), run.call.writer.get_loop()))
                await run.wait(lambda: any(marker in str(r.get('content')) for r in run.host.messages), 45)
            finally:
                allow.set()
            await run.wait(lambda: run.host.connection_number == (3 if refits else 2) and run.call.connected.is_set(), 85)
            await run.quiet()
            assert len(run.provider.connections) == (3 if refits else 2), len(run.provider.connections)
            adopted = await _on_call_loop(run, lambda: (run.host._connection_view is lease.view, lease.caught_up))
            assert adopted == (not refits, not refits), f'(adopted, caught up) for the sealed candidate: {adopted}'
            if not refits:  # the catch-up counts once the successor read it, however long its own loop took
                successor = run.provider.connections[1]
                try:
                    await run.wait(lambda: any(marker in json.dumps(e) for e in successor.sent if 'setup' not in e), 45)
                except AssertionError as exc:
                    raise AssertionError(f'lost: the adopted successor never read the catch-up: {exc}') from None
            delivered(run)
        assert all(wire.closed for wire in run.provider.connections), 'a provider connection outlived the stack'
        delivered(run)  # drained: every frame the successors read is in, and the one catch-up is still the only copy
    asyncio.run(exercise())


async def _on_call_loop(run, read):
    """``read()`` on the call's own loop, where its preparation task, leases and connection view live."""
    async def call():
        return read()
    return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(call(), run.call.writer.get_loop()))


def _ready_lease(task):
    """The first preparation's own outcome: it finished without failing and opened a silent successor."""
    assert not task.cancelled(), 'the first preparation was cancelled'
    assert task.exception() is None, f'the first preparation failed: {task.exception()!r}'
    lease = task.result()
    assert lease is not None and lease.ahead, f'the first preparation opened no silent successor: {lease!r}'
    return lease


def _archive_records(wire):
    """The ordered role records a Gemini setup carries in its system instruction's archive."""
    for event in wire.sent:
        for part in event.get('setup', {}).get('systemInstruction', {}).get('parts', []):
            text = part.get('text', '')
            if 'Ordered host conversation archive follows.' in text:
                return json.loads(text[text.index('\n[') + 1:])
    return []


def _update_records(wire):
    """What a connection was sent after its setup as records: Gemini's user-role update text decoded into the records it
    quotes (each marked with the update's own role), a native conversation item as itself."""
    for event in wire.sent:
        for turn in event.get('clientContent', {}).get('turns', []):
            for part in turn.get('parts', []):
                text = part.get('text', '')
                if text.startswith('Host context update;'):
                    for record in json.loads(text[text.index('\n') + 1:]):
                        yield {**record, 'update_role': turn.get('role')}
        item = event.get('item') if event.get('type') == 'conversation.item.create' else None
        if item and item.get('type') == 'message':
            yield {'role': item.get('role'), 'content': json.dumps(item.get('content'), ensure_ascii=False)}


def _slow_open(monkeypatch, seconds):
    """A candidate's setup takes `seconds` on the wire, like a real open (EM3: about 2 s after a 1.3 s fit)."""
    original = NativeWire.send

    async def send(wire, raw):
        if wire.number >= 2 and 'setup' in json.loads(raw):
            await asyncio.sleep(seconds)
        return await original(wire, raw)
    monkeypatch.setattr(NativeWire, 'send', send)


def test_a_ready_candidate_taken_after_a_loss_still_carries_a_late_answer_as_the_models_words(host_world, monkeypatch):
    """E3, the loss path (E3REV1 Opus S5): the serving connection is lost while a ready candidate waits, and an answer was
    written after that candidate's seal. Adoption itself refuses the candidate, so the answer reaches the next connection
    in its archive as the model's words and in no user-role update."""
    import threading
    _slow_open(monkeypatch, .5)
    text = 'E3-LOSS-ANSWER-AFTER-THE-SEAL'

    async def exercise():
        async with stack(host_world, monkeypatch, 'gemini') as run:
            quiet, allow = run.call.quiet, threading.Event()
            monkeypatch.setattr(run.call, 'quiet', lambda: allow.is_set() and quiet())
            first = run.wire
            await request(run)
            await run.wait(lambda: run.call.preparing is not None and run.call.preparing.done(), 60)
            run.provider.script.append(('say', text))
            first.input_start('loss-owner')
            await run.wait(lambda: run.call.input_open)
            first.input_end('loss-owner', 'A question before the loss.')
            await run.wait(lambda: any(text in str(r.get('content')) for r in run.host.messages), 60)
            await first.websocket.close(code=1012, reason='synthetic serving loss')
            await run.wait(lambda: run.host.connection_number > 1 and run.call.connected.is_set(), 60)
            allow.set()
            serving = run.provider.connections[run.host.connection_number - 1]
            archive = [r for r in _archive_records(serving) if text in str(r.get('content'))]
            updates = [r for w in run.provider.connections[1:] for r in _update_records(w) if text in str(r)]
            assert [r['role'] for r in archive] == ['assistant'] and not updates, (archive, updates)
    asyncio.run(exercise())


def test_typed_words_reach_the_serving_connection_when_a_ready_candidate_is_replaced(host_world, monkeypatch):
    """E3 (E3REV1 Opus F2, his S2 schedule): typed owner words held while a ready candidate waits for quiet are released
    to the serving connection when that candidate turns out stale and is replaced, within the next exchange, not only
    once the owner falls silent."""
    import time
    _slow_open(monkeypatch, 1.2)
    marker = 'E3-OWNER-TYPED-STEERING'

    async def exercise():
        async with stack(host_world, monkeypatch, 'gemini') as run:
            await request(run)
            serving = lambda: run.provider.connections[run.host.connection_number - 1]
            reached = lambda: any(marker in json.dumps(e) for e in serving().sent)
            typed = {}

            async def exchange(i, during=None):
                await asyncio.sleep(.5)
                wire = serving()
                wire.input_start(f'brisk-{i}')
                await asyncio.sleep(.8 if during is None else 1.6)
                if during is not None:
                    await run.wait(lambda: run.call.preparing is not None and run.call.preparing.done(), 60)
                    typed['at'] = time.monotonic()
                    run.mail.put({'text': marker, 'msg_id': 'typed-steering'})
                    await run.wait(lambda: any(marker in str(r.get('content')) for r in run.host.messages), 60)
                await asyncio.sleep(.8)
                run.provider.script.append(('say', f'Brisk answer {i}.'))
                wire.input_end(f'brisk-{i}', f'Brisk question {i}.')
                await run.wait(lambda: any(f'Brisk answer {i}.' in str(r.get('content')) for r in run.host.messages), 60)
            first_seen = None
            for i in range(4):
                await exchange(i, during=True if i == 0 else None)
                if reached():
                    first_seen = i
                    break
            assert first_seen is not None and first_seen <= 1, (first_seen, round(time.monotonic() - typed['at'], 1))
    asyncio.run(exercise())


def test_a_renewal_due_while_its_answer_still_plays_seals_after_that_answer(host_world, monkeypatch):
    """E3 (E3REV1 Opus S4/F7): a window renewal is due at an answer's receipt while that answer still plays. On an engine
    whose updates cannot carry the model's role the candidate waits for that answer to be written before sealing its fit,
    so the first candidate already holds it as the model's words: two sockets, no discarded candidate."""
    import base64
    import threading
    _slow_open(monkeypatch, .5)
    text = 'E3-ANSWER-STILL-PLAYING'

    async def exercise():
        async with stack(host_world, monkeypatch, 'gemini') as run:
            due, real_due, real_done = threading.Event(), run.host.renewal_due, run.host.response_done

            def done(response, **kwargs):
                result = real_done(response, **kwargs)
                if text in run.wire.spoken:
                    due.set()
                return result
            monkeypatch.setattr(run.host, 'response_done', done)
            monkeypatch.setattr(run.host, 'renewal_due', lambda: due.is_set() and run.host.connection_number == 1 or real_due())
            first = run.wire
            first.input_start('playing-owner')
            await run.wait(lambda: run.call.input_open)
            first.put({'voiceActivity': {'type': 'ACTIVITY_END'}})
            first.put({'serverContent': {'inputTranscription': {'text': 'A question.'}}})
            first.begin()
            first.spoken.append(text)
            pcm = base64.b64encode(b'\x01\x00' * int(24000 * .6)).decode()
            first.put({'serverContent': {'modelTurn': {'parts': [{'inlineData': {'mimeType': 'audio/pcm;rate=24000', 'data': pcm}}]},
                                         'outputTranscription': {'text': text}}})
            first.complete()
            await run.wait(lambda: run.host.connection_number > 1 and run.call.connected.is_set(), 60)
            archive = [r for r in _archive_records(run.provider.connections[-1]) if text in str(r.get('content'))]
            assert len(run.provider.connections) == 2 and [r['role'] for r in archive] == ['assistant'], (
                len(run.provider.connections), archive)
    asyncio.run(exercise())


def test_a_talking_owner_spends_one_refit_per_renewal_and_the_call_still_switches(host_world, monkeypatch):
    """E3 liveness (E3REV1 Opus P2/FX5): a Gemini candidate dropped for an answer after its seal is refitted once per
    renewal. An exchange finishes after each candidate seals its setup. The first forces a refit.
    The second must reach the adopted socket as a model turn, along with the withheld tool result."""
    import base64

    async def exercise():
        async with stack(host_world, monkeypatch, 'gemini') as run:
            first = run.wire
            send = NativeWire.send

            async def exchange_during_setup(wire, raw):
                if wire.number in (2, 3) and 'setup' in json.loads(raw):
                    # A sealed candidate cannot take over between VAD and the old socket's answer.
                    assert run.host.connection_number == 1
                    item = f'p2-{wire.number}'
                    answer = f'Brisk answer {wire.number}.'
                    first.input_start(item)
                    await run.wait(lambda: run.call.input_open, 60)
                    run.provider.script.append(('say', answer))
                    first.input_end(item, f'Brisk question {wire.number}.')
                    await run.wait(lambda: any(answer in str(r.get('content')) for r in run.host.messages), 60)
                return await send(wire, raw)

            monkeypatch.setattr(NativeWire, 'send', exchange_during_setup)
            first.begin()
            first.spoken.append('One moment, I will look.')
            pcm = base64.b64encode(b'\x01\x00' * int(24000 * .8)).decode()
            first.put({'serverContent': {'modelTurn': {'parts': [{'inlineData': {'mimeType': 'audio/pcm;rate=24000', 'data': pcm}}]},
                                         'outputTranscription': {'text': 'One moment, I will look.'}}})
            first.put({'toolCall': {'functionCalls': [{'id': 'p2-call', 'name': 'enable_tools', 'args': {'tools': 'read_file'}}]}})
            first.complete()
            await run.wait(lambda: run.call.tool_refit.is_set(), 60)
            await run.wait(lambda: run.host.connection_number > 1 and run.call.connected.is_set()
                           and not run.call.tool_refit.is_set(), 60)
            assert len(run.provider.connections) == 3, 'one refit must suffice despite the second late answer'
            serving = run.provider.connections[run.host.connection_number - 1]

            def late_answers():
                return [part['text'] for e in serving.sent for turn in e.get('clientContent', {}).get('turns', ())
                        if turn['role'] == 'model' for part in turn['parts']]

            await run.wait(lambda: 'Brisk answer 3.' in late_answers(), 60)
            assert late_answers() == ['Brisk answer 3.']
            archive = _archive_records(serving)
            assert [r['role'] for r in archive if 'Brisk answer 2.' in str(r.get('content'))] == ['assistant']
            result, = [r for r in archive if r['role'] == 'tool' and r.get('tool_call_id') == 'p2-call']
            assert 'read_file' in result['content'] and 'p2-call' not in first.outputs
    asyncio.run(exercise())


def test_a_thinking_turn_left_in_progress_does_not_hold_the_fit_that_carries_its_withheld_result(host_world, monkeypatch):
    """E3REV2 Opus F1/S6, Astra 3.1: on Gemini's extended thinking a turn that issued enable_tools ends IN_PROGRESS and IDLE
    comes much later (paid EM4, D3: 20-65 s, never before the switch), while the result waits for a fresh connection. The
    wait before sealing reads what makes an answer in flight as refit_ready does, not response_open, so the candidate is
    fitted at once: the call switches with two sockets and the result reaches the new connection, with no IDLE ever sent."""
    import time
    _slow_open(monkeypatch, 1.2)

    async def exercise():
        async with stack(host_world, monkeypatch, 'gemini', thinking=True) as run:
            first = run.wire
            first.calls_in_progress = True
            await run.quiet()  # the opening greeting's own IDLE comes before the call
            called, before = time.monotonic(), len(first.received)
            first.tool('s6-call', 'enable_tools', {'tools': 'read_file'})
            await run.wait(lambda: run.call.tool_refit.is_set(), 60)
            assert run.call.response_open, 'the turn is left IN_PROGRESS, as the paid journals show'
            await run.wait(lambda: run.host.connection_number > 1 and run.call.connected.is_set(), 30)
            switched = round(time.monotonic() - called, 2)
            await run.wait(lambda: 's6-call' in json.dumps(run.provider.connections[1].sent), 30)
            print('S6 call_to_switch', switched, 'sockets', len(run.provider.connections), flush=True)
            assert len(run.provider.connections) == 2 and not any(
                'IDLE' in json.dumps(e) for e in first.received[before:]), 'switched with no IDLE, on the first candidate'
    asyncio.run(exercise())


@pytest.mark.parametrize('ending', ['candidate-transport-closed', 'renewal-abandoned-after-the-refit'])
def test_the_one_answer_refit_belongs_to_one_renewal(host_world, monkeypatch, ending):
    """E3REV2 Opus F3, Astra 3.2: the one refit a late answer earns is charged only when an answer replaced a healthy
    candidate, and belongs to that renewal. A candidate lost at its own transport with a late answer in its tail charges
    nothing; a renewal that spent its refit and then ended without adoption (its next open failed) leaves the next
    renewal its own. Either way the next renewal's candidate that misses a late answer is refitted: the answer reaches
    the serving connection in its setup archive as the model's words, never as a catch-up turn."""
    import threading
    _slow_open(monkeypatch, .3)

    async def exercise():
        async with stack(host_world, monkeypatch, 'gemini') as run:
            quiet, allow = run.call.quiet, threading.Event()
            monkeypatch.setattr(run.call, 'quiet', lambda: allow.is_set() and quiet())
            original, opens = run.host.prepare_session, []

            async def prepare(options):
                opens.append(1)
                if ending == 'renewal-abandoned-after-the-refit' and len(opens) == 2:
                    raise OSError('synthetic failed candidate open')  # after the first candidate was replaced
                return await original(options)
            monkeypatch.setattr(run.host, 'prepare_session', prepare)

            async def late(text):
                async def written():
                    await run.call.rows.put(dict(speaker='ouroboros', text=text, item_id=text, heard=False,
                                                 played_ms=1000, completed=True))
                await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(written(), run.call.writer.get_loop()))
                await run.wait(lambda: any(text in str(r.get('content')) for r in run.host.messages), 45)

            await request(run)
            await run.wait(lambda: run.call.preparing is not None and run.call.preparing.done(), 45)
            await late('E3-FIRST-RENEWAL-LATE-ANSWER')
            if ending == 'candidate-transport-closed':
                lease = run.call.preparing.result()
                await run.provider.connections[1].websocket.close(code=1012, reason='synthetic candidate loss')
                # Lost while it waits, as this case says: its own reader has read the close before quiet is allowed
                # (``stale()``). The provider's close handshake does not wait for that reader, which runs on the host's
                # loop: a quiet commitment that comes first adopts it, meets ``prepared_stale`` and opens a third,
                # sequential connection (Windows, run 47080687426), the other ordering this case does not pin.
                await run.wait(lambda: lease.reader is not None and lease.reader.task.done(), 45)
            allow.set()
            await run.wait(lambda: run.call.preparing is None and not run.call.renewing, 45)  # the renewal ended unadopted
            assert run.host.connection_number == 1, (run.host.connection_number, run.host.timing.get('connections'))
            spent = run.host.state.get('answer_refit_spent')
            assert spent == (None if ending == 'candidate-transport-closed' else run.host._renewal_number), spent
            await run.quiet()
            await late('E3-AN-EXCHANGE-BETWEEN')  # a completed exchange opens the retry latch the failed renewal left
            allow.clear()
            await request(run)  # the next renewal
            await run.wait(lambda: run.call.preparing is not None and run.call.preparing.done(), 45)
            answer = 'E3-NEXT-RENEWAL-LATE-ANSWER'
            await late(answer)
            allow.set()
            await run.wait(lambda: run.host.connection_number > 1 and run.call.connected.is_set(), 60)
            serving = run.provider.connections[run.host.connection_number - 1]
            archive = [(r['role'], r['content']) for r in _archive_records(serving) if answer in str(r.get('content'))]
            turns = [e for w in run.provider.connections[1:] for e in w.sent if answer in json.dumps(e) and 'setup' not in e]
            assert archive == [('assistant', answer)] and not turns, (archive, turns)
    asyncio.run(exercise())
