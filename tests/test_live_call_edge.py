"""A live call at the edge of its window (29.11.2026 EP3): the engine serves past the host's declared window.

EP3 call 1: a first OpenAI call admitted cold reported 296,494 input tokens on its greeting, above the declared 290,666;
the host's own refit was refused and the first owed item ended the call with context_capacity while the person spoke.
Over the real host, the real OpenAI adapter and the loopback native wire: the identity of this test's cloned world is
padded so the cold estimate is EP3-sized and the first receipt teaches a sane density, and every receipt reports EP3's
input. What is owed must reach the serving connection; only the engine's own refusal ends the call.
"""
import asyncio
import json

import pytest

from tests._extension_loader_shared import _clear_loader_state  # noqa: F401
from tests._live_stack import stack
from tests._live_world import host_world as host_world
from tests import _live_stack_wire

EP3_INPUT = 296_494  # EP3 call 1, wire record 1431
PAD_TOKENS = 224_000  # the stack's own install is ~17k estimator units; EP3's cold estimate was 241,847


def pad_identity(world):
    from ouroboros.memory import Memory
    identity = Memory(world.env.drive_root, world.env.repo_dir).identity_path()
    identity.parent.mkdir(parents=True, exist_ok=True)
    words, size, i = ['## Synthetic padding (edge test only)'], 0, 0
    while size < PAD_TOKENS * 4:
        words.append(f'Synthetic archive sentence {i} about project {i % 97} and sensor {i % 13}.')
        size += len(words[-1]) + 1
        i += 1
    old = identity.read_text(encoding='utf-8') if identity.exists() else ''
    identity.write_text(old + '\n\n' + '\n'.join(words), encoding='utf-8')


def heavy_receipts(monkeypatch):
    real_init = _live_stack_wire.NativeWire.__init__
    def heavy(self, engine, number, script):
        real_init(self, engine, number, script)
        self.prompt = EP3_INPUT  # the engine counts the whole history it serves on every receipt
    monkeypatch.setattr(_live_stack_wire.NativeWire, '__init__', heavy)


def refused_fits(run):
    return [json.loads(line['raw']) for line in run.journal() if line.get('direction') == 'host'
            and json.loads(line['raw']).get('type') == 'call.fit_refused']


def times_written(wire, text):
    return sum(text in json.dumps(event, ensure_ascii=False) for event in wire.sent)


def test_a_call_served_past_its_window_delivers_everything_owed_on_one_connection(host_world, monkeypatch):
    """Admitted cold, a receipt above the declared window, then a native tool result, a room row, the owner's typed
    words and an offer: the call stays up on its one connection, each reaches the wire once, no refit is refused."""
    pad_identity(host_world)
    heavy_receipts(monkeypatch)
    async def scenario():
        async with stack(host_world, monkeypatch, 'openai') as run:
            wire = run.wire
            assert len(run.provider.connections) == 1, 'the receipt itself asked no refit'
            assert run.host._held_input == EP3_INPUT > run.host.model.facts.conversation_window_tokens
            wire.tool('edge-lang', 'set_call_languages', {'languages': ['ru-RU']})
            await run.wait(lambda: 'edge-lang' in wire.outputs)
            await run.quiet()
            room = 'Synthetic room row at the edge.'
            run.page.send({'type': 'context', 'source': 'edge-note', 'text': room})
            await run.wait(lambda: times_written(wire, room))
            await run.quiet()
            words = 'Synthetic owner words typed at the edge.'
            run.mail.put({'text': words, 'msg_id': 'edge-owner'})
            await run.wait(lambda: times_written(wire, words))
            await run.quiet()
            run.page.share(True)
            await run.wait(lambda: times_written(wire, 'started showing the screen'))
            await run.quiet()
            assert len(run.provider.connections) == 1 and run.call.connected.is_set()
            assert [times_written(wire, text) for text in (room, words, 'started showing the screen')] == [1, 1, 1]
            assert list(wire.outputs) == ['edge-lang']
            assert refused_fits(run) == []
            fact = "crossed this engine's declared window of 290,666"
            assert times_written(wire, fact) == 1, 'told once per serving conversation, however many receipts'
            [told] = [event for event in wire.sent if fact in json.dumps(event)]
            assert told.get('type') == 'conversation.item.create' and '296,494' in json.dumps(told)
            assert sum(fact in str(row.get('content')) for row in run.host.messages) == 1
        assert run.result[1]['execution_status'] == 'ok', run.result
    asyncio.run(scenario())


class _Recording(dict):
    """A dict that remembers every key ever set, so a refit armed or a range saved and then cleared is still seen."""
    def __init__(self, *args):
        super().__init__(*args)
        self.set_keys = []

    def __setitem__(self, key, value):
        self.set_keys.append((key, value))
        super().__setitem__(key, value)


def test_a_grok_call_serves_its_whole_length_on_one_connection(host_world, monkeypatch):
    """The owner's decision of 03.12.2026, on EM5's shape (paid: 10 renewal requests, 8 opens, 3 refused fits in 311 s),
    with the opening itself measured near its line (GROKREV1 Astra 2, Opus F4): the call's text grows by real estimator
    receipts across 70,000, to 80,000 exactly and past it, while an owner row, an offer, a catalogue change with its result
    and a large exact-reader result arrive. No renewal is requested and one socket serves; each tool call id is written
    natively exactly once with its complete canonical output; the changed catalogue is declared natively by exact name;
    no refit is ever armed and no range ever saved; at 80,000 no fact; past it exactly one wire item, written after the
    owed answer, and no response.create after it before the next owner turn."""
    from copy import copy
    from ouroboros.context_budget import bound_host_row
    from ouroboros.contracts.live_conversation import ContextUpdate
    from ouroboros.memory import Memory

    identity = Memory(host_world.env.drive_root, host_world.env.repo_dir).identity_path()
    identity.parent.mkdir(parents=True, exist_ok=True)
    before = identity.read_text(encoding='utf-8') if identity.exists() else ''
    # The padding (four letters a token) opens the call midway between the bounds asserted below. When the call's own
    # words drift out of them, move this number and not the bounds: the growth that follows has to cross 70,000.
    identity.write_text(before + '\nSynthetic fixture padding.\n' + 'P' * 214500, encoding='utf-8')
    read_lines = [f'Source line {i:04d}: complete native result in the fixture.' for i in range(700)]
    (host_world.env.repo_dir / 'em5-whole.txt').write_text('\n'.join(read_lines) + '\n', encoding='utf-8')
    crossing = "crossed this engine's declared window of 80,000"

    async def exercise():
        async with stack(host_world, monkeypatch, 'grok') as live:
            host, wire, call = live.host, live.wire, live.call
            opening = host._prepared_view[0]['fit']['measurement']
            assert 67_500 <= opening['estimated_input_tokens'] <= 70_000 and opening['capacity_deficit_tokens'] == 0
            host.state = _Recording(host.state)
            host._tool_delivery_fallbacks = _Recording()
            requests, real = [], call.request_renewal

            def counted(*a, **k):
                if not call.renewing:
                    requests.append(a or k)
                return real(*a, **k)
            monkeypatch.setattr(call, 'request_renewal', counted)
            words = 'Typed arrival in the original room. ' + 'W' * max(1000, (70300 - host._held_input) * 4)
            live.provider.script.append(('say', 'I heard the typed arrival.'))
            live.mail.put({'text': words, 'msg_id': 'em5-owner'})
            await live.wait(lambda: 'I heard the typed arrival.' in wire.spoken)
            await live.quiet()
            assert 70_000 < host._held_input < 80_000, host._held_input
            live.page.share(True)
            await live.wait(lambda: any('started showing the screen' in str(e) for e in wire.sent))
            await live.quiet()
            cue = 'Context answered 1-5.'  # the enablement's answer: its caption must be canonical before the pricing
            live.provider.script.append(('say', cue))
            enable_at = len(wire.sent)
            wire.tool('em5-enable', 'enable_tools', {'tools': 'read_file'})
            await live.wait(lambda: 'em5-enable' in wire.outputs and any(r.get('content') == cue for r in host.messages))
            await live.quiet()

            async def write_calibrated_fact(target):
                # Measured canonical text written silently; the receipt still comes from the adapter's real accounting.
                view = host._connection_view
                probe_view = copy(view)
                prefix = f'Synthetic text to price a receipt at {target}. '

                def predicted(n):
                    row = bound_host_row('call_fact', '[Host fact; not owner words]\n' + prefix + 'X' * n)
                    probe_view.messages = [*view.messages, row]
                    return view._selected_raw_estimate + max(0, probe_view._text_estimate() - view._selected_text_estimate)
                low, high = 0, max(100, (target - predicted(0) + 10) * 5)
                while low < high:
                    mid = (low + high) // 2
                    if predicted(mid) < target:
                        low = mid + 1
                    else:
                        high = mid
                assert predicted(low) == target, (predicted(0), low, predicted(low), target)
                await host.record_fact(prefix + 'X' * low)
                await call.session.send(ContextUpdate((host.messages[-1],), respond=False))

            await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(write_calibrated_fact(80000), call.writer.get_loop()))
            await live.quiet()
            wire.begin()
            marker = wire.active
            wire.complete()
            await live.wait(lambda: marker in host.completed)
            await live.quiet()
            assert host._held_input == 80_000 and not any(crossing in str(r) for r in host.messages), host._held_input
            assert not any(crossing in str(e) for e in wire.sent), 'no fact at equality'
            await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(write_calibrated_fact(80400), call.writer.get_loop()))
            await live.quiet()
            owes, answer = [], wire.answer

            def hold_answer():
                if 'em5-read' in wire.outputs:
                    owes.append(True)
                else:
                    answer()
            monkeypatch.setattr(wire, 'answer', hold_answer)
            read_at = len(wire.sent)
            wire.tool('em5-read', 'read_file', {'root': 'system_repo', 'path': 'em5-whole.txt'})
            await live.wait(lambda: owes and any(crossing in str(r) for r in host.messages))
            assert not any(crossing in str(e) for e in wire.sent), 'the fact waits while the answer is owed'
            monkeypatch.setattr(wire, 'answer', answer)
            live.provider.script.append(('say', 'I have the complete result now.'))
            answer()
            await live.wait(lambda: 'I have the complete result now.' in wire.spoken
                            and any(crossing in str(e) for e in wire.sent))
            await live.quiet()
            [at] = [i for i, event in enumerate(wire.sent) if crossing in str(event)]
            spoken_at = max(i for i, e in enumerate(wire.sent) if e.get('type') == 'response.create')
            assert spoken_at < at and wire.sent[at].get('type') == 'conversation.item.create', (spoken_at, at)
            assert not any(e.get('type') == 'response.create' for e in wire.sent[at + 1:]), 'told silently'
            await live.owner_says('One later owner receipt.')
            await live.quiet()
            outputs = [e['item'] for e in wire.sent if e.get('type') == 'conversation.item.create'
                       and e['item'].get('type') == 'function_call_output']
            assert [item['call_id'] for item in outputs] == ['em5-enable', 'em5-read'], 'each call id written once'
            for item in outputs:
                [canonical] = [row['content'] for row in host.messages if row.get('tool_call_id') == item['call_id']]
                assert item['output'] == canonical, item['call_id']
            assert all(line in outputs[-1]['output'] for line in read_lines), 'the large result went whole'
            # The reader is declared natively once, after its enablement and before its first use (GROKREV2 Astra 4).
            with_reader = [i for i, e in enumerate(wire.sent)
                           if 'read_file' in {t['name'] for t in e.get('session', {}).get('tools', ())}]
            assert len(with_reader) == 1 and enable_at <= with_reader[0] < read_at, (with_reader, enable_at, read_at)
            # The owner's typed words and the offer reach the wire whole, once each (GROKREV2 Astra 2).
            assert [times_written(wire, text) for text in (words, 'started showing the screen')] == [1, 1]
            assert (len(requests), len(live.provider.connections)) == (0, 1), (requests, len(live.provider.connections))
            assert ('refit', True) not in host.state.set_keys and not host._tool_delivery_fallbacks.set_keys
            assert sum(crossing in str(e) for e in wire.sent) == sum(crossing in str(r) for r in host.messages) == 1
        assert live.result[1]['execution_status'] == 'ok', live.result
    asyncio.run(exercise())


def test_the_engine_rejecting_a_required_write_past_the_window_ends_typed_with_its_reason(host_world, monkeypatch):
    """The negative: the serving engine itself refuses the owed write, so the call ends with the engine's reason,
    never the host's capacity sentence."""
    pad_identity(host_world)
    heavy_receipts(monkeypatch)
    async def scenario():
        async with stack(host_world, monkeypatch, 'openai') as run:
            wire, send = run.wire, run.wire.send
            async def refuse_outputs(raw):
                event = json.loads(raw)
                if event.get('type') == 'conversation.item.create' and event['item'].get('type') == 'function_call_output':
                    wire.sent.append(event)
                    wire.put({'type': 'error', 'error': {'type': 'invalid_request_error',
                                                         'code': 'synthetic_rejected_write'}})
                    return
                await send(raw)
            monkeypatch.setattr(wire, 'send', refuse_outputs)
            wire.tool('edge-refused', 'set_call_languages', {'languages': ['ru-RU']})
            await run.wait(run.running.done)
        assert run.result[1]['reason_code'] == 'provider_error', run.result
        assert refused_fits(run) == []
    asyncio.run(scenario())


def planning_host(facts, *, record=None, held=0, growth=0, serving=True, pending=0, session=None):
    from types import SimpleNamespace
    return SimpleNamespace(model=SimpleNamespace(facts=facts), state={'serving_policy': True} if serving else {},
        _renewal_window=record, _renewal_facts=facts if record is not None else None, _held_input=held,
        _selected_raw_estimate=held, _physical_context=SimpleNamespace(measurement_density=1.0), _growth=growth,
        _history_estimate=lambda: pending, _history_at_receipt=0,
        _connection_view=SimpleNamespace(_context_session=session))  # where production reads the serving session


def test_a_provider_route_serves_its_window_and_asks_a_fresh_fit_one_past_it():
    """Admission keeps window minus reserve; a serving connection is due only past the window itself, the public
    frame (an external feature) stays as it was, and an acceptance that superseded the declaration plans at that
    acceptance plus the working reserve, never a refusal plus it."""
    from ouroboros.context_window import WindowLimit, WindowRecord
    from ouroboros.contracts.realtime import RouteFacts
    from ouroboros.live_context_view import renewal_due
    facts = RouteFacts(conversation_window_tokens=290_666, working_reserve_tokens=10_000, basis='provider')
    due = lambda held, **kw: renewal_due(planning_host(facts, held=held - 70, growth=70, **kw))
    assert (due(280_666), due(290_666), due(290_667)) == (False, False, True)
    assert (due(280_666, serving=False), due(280_667, serving=False)) == (False, True)  # public frame: equality serves
    declared = WindowRecord('route', total=WindowLimit(290_666, 'total', 'catalog'), reserve=12_485)
    assert (due(290_666, record=declared), due(290_667, record=declared)) == (False, True)
    accepted = WindowRecord('route', input=WindowLimit(296_494, 'input', 'accepted'), reserve=65_536)
    assert (due(306_494, record=accepted), due(306_495, record=accepted)) == (False, True)
    assert due(296_494 + 65_536 - 1, record=accepted, serving=False), 'the public frame is unchanged'
    refused = WindowRecord('route', input=WindowLimit(296_494, 'input', 'refusal'), reserve=65_536)
    assert (due(296_494, record=refused), due(296_495, record=refused)) == (False, True)


def test_an_estimator_route_that_serves_past_its_window_has_no_host_size_line():
    """The owner's decision of 03.12.2026: a Grok call uses the engine's whole length. Its session declares
    serves_past_window, so under the bundled call's serving policy it is never due by size and nothing is held back for
    size, whatever the held input, pending history or growth; its public frame, and an otherwise identical estimator route
    without the declaration, keep the admission line (due one past 70,000)."""
    from types import SimpleNamespace
    from ouroboros.contracts.realtime import RouteFacts
    from ouroboros.live_context_view import renewal_due, serving_delivery_room, serving_frame
    from skills.grok_realtime.plugin import CATALOG, GrokSession
    facts = CATALOG.models[0].facts
    assert (facts.basis, facts.conversation_window_tokens, facts.working_reserve_tokens) == ('estimator', 80_000, 10_000)
    grok = GrokSession.__new__(GrokSession)
    assert grok.serves_past_window is True
    for held, pending, growth in ((70_000, 0, 0), (69_930, 0, 71), (80_001, 0, 0), (10**9, 10**9, 10**9)):
        host = planning_host(facts, held=held, pending=pending, growth=growth, session=grok)
        assert serving_frame(host) == (None, 0) and not renewal_due(host), (held, pending, growth)
        assert serving_delivery_room(host, [{'role': 'user', 'content': 'x' * 400_000}], []) is None
    due = lambda held, **kw: renewal_due(planning_host(facts, held=held - 70, growth=70, **kw))
    assert (due(70_000, session=grok, serving=False), due(70_001, session=grok, serving=False)) == (False, True)
    plain = SimpleNamespace(serves_past_window=False)  # an estimator route that may refuse past its window
    assert (due(70_000, session=plain), due(70_001, session=plain)) == (False, True)
    assert (due(70_000), due(70_001)) == (False, True), 'no serving session declared: the admission line'
    unknown = RouteFacts(conversation_window_tokens=None, working_reserve_tokens=10_000, basis='provider')
    assert not renewal_due(planning_host(unknown, held=10**9)), 'an unknown window keeps its behaviour'


@pytest.mark.parametrize('incumbent,candidate,policy', [(False, True, True), (True, False, True), (True, True, False)],
                         ids=['candidate-declares', 'incumbent-declares', 'no-serving-policy'])
def test_the_frame_and_the_catch_up_read_the_owning_session_under_the_policy(host_world, monkeypatch, incumbent,
                                                                             candidate, policy):
    """GROKREV1 (Astra's binding probe, Opus F3): the frame reads the session that serves, and an opened candidate takes a
    tail past its line only when its own session declares serves_past_window under the bundled call's serving policy; a
    declared candidate without that policy (a feature on the public frame) still refuses it, catch_up() False."""
    from dataclasses import replace
    from ouroboros.contracts.live_conversation import LiveOptions
    from ouroboros.live_context_view import serving_frame
    from skills.grok_realtime.plugin import CATALOG
    from tests._live_world import FakeSession

    host = host_world.host
    host.model = replace(host.model, facts=CATALOG.models[0].facts)
    host.state['serving_policy'] = policy
    active, leases, caught = [], [], []
    open_session = FakeSession.open

    async def open_with_declaration(session):
        await open_session(session)
        if (incumbent, candidate)[len(active)]:
            session.serves_past_window = True
        active.append(session)

    async def send_tail(session, command):
        caught.append(command)
    monkeypatch.setattr(FakeSession, 'open', open_with_declaration)
    monkeypatch.setattr(FakeSession, 'send', send_tail, raising=False)

    async def first(session):
        assert host._connection_view._context_session is session
        assert (serving_frame(host) == (None, 0)) is (incumbent and policy)
        lease = await host.prepare_session(LiveOptions())
        leases.append(lease)
        row = {'role': 'user', 'content': 'Oversized ordinary arrival. ' * 14000}
        host.messages.append(row)
        host._context_changed()
        await lease.measure_catch_up()
        assert lease.catch_up() is (candidate and policy), (candidate, policy)
        if not lease.catch_up():
            row['content'] = 'A fitting replacement in this disposable fixture.'
            host._context_changed()
            await lease.measure_catch_up()
            assert lease.catch_up() is True

    async def second(session):
        assert host._connection_view._context_session is session is active[1]
        assert (serving_frame(host) == (None, 0)) is (candidate and policy)
        assert len(caught) == 1 and caught[0].respond is False

    async def run():
        await host.session(first, LiveOptions())
        try:
            await leases[0].run(second)
        finally:
            await leases[0].close()
    asyncio.run(run())


def full_serving_window(run):
    """Fill the serving connection to its own line, on every later receipt too, so anything owed is past it."""
    from ouroboros.live_context_view import serving_frame
    host = run.host
    window, reserve = serving_frame(host)
    line = window - reserve
    for wire in run.provider.connections:
        wire.prompt = line
    # The connection's own view too: an estimator route republishes it to the host on every completed answer.
    for target in {id(host): host, id(host._connection_view): host._connection_view}.values():
        if host.model.facts.basis == 'estimator':
            target._selected_raw_estimate += max(0, line - target._held_input)
        target._held_input = line
        target._history_at_receipt = target._history_estimate()
        target._serving_history_at_receipt = target._serving_history_estimate()


@pytest.mark.parametrize('engine', ['openai', 'grok', 'gemini'])
def test_a_refused_refit_at_the_edge_leaves_everything_owed_to_the_serving_connection(host_world, monkeypatch, engine):
    """Every successor is refused at the line: a native tool result, a room row, the owner's typed words and an offer
    each reach the one serving connection once, and the call stays up. Grok's session declares serves_past_window (no
    size line at all), so its case runs as an estimator adapter without the declaration, the route that still renews."""
    from ouroboros.contracts.realtime import RealtimeSetupError
    async def scenario():
        async with stack(host_world, monkeypatch, engine) as run:
            host, wire = run.host, run.wire
            if engine == 'grok':
                monkeypatch.setattr(type(run.call.session), 'serves_past_window', False)
            refused = []
            async def refuse(options):
                refused.append(options)
                error = RealtimeSetupError('context_capacity', 'protected remainder does not fit')
                error.source_revision = host._history_version
                raise error
            monkeypatch.setattr(host, 'prepare_session', refuse)
            full_serving_window(run)
            wire.tool('edge-lang', 'set_call_languages', {'languages': ['ru-RU']})
            await run.wait(lambda: 'edge-lang' in wire.outputs)
            await run.quiet()
            room, words = 'Synthetic room row past the line.', 'Synthetic owner words typed past the line.'
            run.page.send({'type': 'context', 'source': 'edge-note', 'text': room})
            await run.wait(lambda: times_written(wire, room))
            run.mail.put({'text': words, 'msg_id': 'edge-owner'})
            await run.wait(lambda: times_written(wire, words))
            run.page.share(True)
            await run.wait(lambda: times_written(wire, 'started showing the screen'))
            await run.quiet()
            assert len(run.provider.connections) == 1 and not run.running.done()
            assert [times_written(wire, text) for text in (room, words, 'started showing the screen')] == [1, 1, 1]
            assert list(wire.outputs) == ['edge-lang'] and refused, 'a successor was asked and refused at the line'
        assert run.result[1]['execution_status'] == 'ok', run.result
    asyncio.run(scenario())


def test_a_history_that_only_grew_gets_no_second_fit_and_a_newly_cuttable_exchange_does(host_world):
    """After a refused speculative fit, the owner's further words and a typed room row change nothing a successor
    could shed: no second fit. A completed answer makes the older exchange spendable by the physical cut: one more."""
    from dataclasses import replace
    from ouroboros.contracts.realtime import RealtimeSetupError
    from ouroboros.contracts.live_conversation import LiveOptions
    from skills.live_conversation.driver import _Call
    host = host_world.host
    host.model = replace(host.model, facts=replace(host.model.facts,
                         conversation_window_tokens=50000, working_reserve_tokens=10000))
    async def consume(session):
        await host.caption('owner', 'Exact old owner words. ' * 10000, 'large-old-turn')
        call = _Call(host)
        call.session = session
        prepare, attempts = host.prepare_session, []
        async def counted(options):
            attempts.append(host._history_version)
            return await prepare(options)
        host.prepare_session = counted
        call.request_renewal()
        await asyncio.gather(call.preparing, return_exceptions=True)
        assert isinstance(call.preparing.exception(), RealtimeSetupError)
        await call.check_preparation()
        await host.caption('owner', 'More owner words in the same long turn.', 'still-speaking')
        await host.observe_context({'role': 'user', 'content': 'A typed room row arriving meanwhile.'})
        assert call.request_renewal() is False and len(attempts) == 1, 'a history that only grew'
        await host.caption('ouroboros', 'The serving voice answered.', 'middle-answer', completed=True)
        call.request_renewal()
        await asyncio.sleep(0)
        try:
            assert len(attempts) == 2, 'a completed exchange makes the older one spendable'
        finally:
            await call.close_preparation()
    asyncio.run(host.session(consume, LiveOptions()))


def test_a_result_the_projector_left_whole_asks_no_refit_and_a_refused_catalogue_still_rolls_back(host_world):
    """Past the window a small result is shown whole (nothing projected): it must not arm a refit. A refused tool
    proposal rolls back even when an unrelated typed row moved the history revision since."""
    import copy
    from dataclasses import replace
    from ouroboros.contracts.live_conversation import LiveOptions
    from ouroboros.live_tool_lane import restore_serving_catalog
    host = host_world.host
    host.model = replace(host.model, facts=replace(host.model.facts,
                         conversation_window_tokens=50000, working_reserve_tokens=10000))
    async def consume(session):
        host.state['serving_policy'] = True
        host._held_input = 50015
        host._history_at_receipt = host._history_estimate()
        host._serving_history_at_receipt = host._serving_history_estimate()
        call = {'id': 'small', 'type': 'function', 'function': {'name': 'list_available_tools',
                                                                    'arguments': '{"namespace": "no_such_namespace"}'}}
        await host.tool_batch([call])
        assert not host.state.get('refit') and not getattr(host, '_tool_delivery_fallbacks', {})
        delivered = copy.deepcopy(list(host.schemas))
        proposed = [*delivered, {'type': 'function', 'function': {'name': 'later_tool', 'description': 'x',
                                                                  'parameters': {'type': 'object'}}}]
        host.schemas[:] = proposed
        revision = host._history_version
        await host.observe_context({'role': 'user', 'content': 'An unrelated typed row.'})
        assert host._history_version != revision
        note = await restore_serving_catalog(host, proposed, delivered, revision)
        assert note is not None and host.schemas == delivered and 'later_tool' in note['content']
    asyncio.run(host.session(consume, LiveOptions()))


def test_a_successor_gone_stale_while_preparing_leaves_the_serving_connection_to_carry_on(host_world, monkeypatch):
    """Astra's stale handoff (consilium edge3, own/stale-handoff-then-refused.json): a tool effect completes while a
    successor prepares and the owner types a turn no fresh fit can hold. A live incumbent must not be retired for a
    stale successor: the effect ran once, its result and the owner's words each reach the incumbent's wire once, the
    call stays up, and a later fit can still adopt."""
    from tests.test_live_tool_continuity import Held
    slow = Held(monkeypatch)
    async def scenario():
        async with stack(host_world, monkeypatch, 'gemini') as live:
            first = live.wire
            first.tool('effect-on-issuing-socket', 'list_available_tools', {})
            tail = 'EDGE-STALE-TAIL-END'
            try:
                await slow.started()
                live.host.state['refit'] = True
                await live.wait(lambda: live.call.preparing is not None and live.call.preparing.done(), 45)
                assert len(live.provider.connections) == 2 and live.call.connected.is_set()
                text = 'A deliberately large synthetic owner turn, delivered during preparation. ' * 11500 + tail
                live.mail.put({'text': text, 'msg_id': 'edge-late-owner'})
                await live.wait(lambda: any(tail in str(row.get('content', '')) for row in live.call.pending_context_rows), 45)
            finally:
                slow.release.set()
            on_first = lambda: (sum(tail in json.dumps(frame) for frame in first.sent),
                                'effect-on-issuing-socket' in first.outputs)
            await live.wait(lambda: on_first() == (1, True), 90)
            await live.quiet()
            assert not live.running.done() and slow.effects == ['list_available_tools']
            assert sum(tail in json.dumps(frame) for wire in live.provider.connections for frame in wire.sent) == 1
        assert live.result[1]['execution_status'] == 'ok', live.result
    asyncio.run(scenario())


def test_a_speculative_refusal_arriving_after_a_transport_loss_keeps_the_recovery(host_world):
    """Astra's order: the loss already owns the transition (a resume), so the late refusal settles only its candidate."""
    from ouroboros.contracts.realtime import RealtimeSetupError
    from skills.live_conversation.driver import _Call
    async def exercise():
        host = host_world.host
        call = _Call(host)
        async def refusal():
            error = RealtimeSetupError('context_capacity', 'synthetic speculative refusal')
            error.source_revision = host._history_version
            raise error
        call.preparing = asyncio.create_task(refusal())
        await asyncio.gather(call.preparing, return_exceptions=True)
        call.lost_connection(resuming=True)
        assert (call.provider_closed, call.renewing, call.resume) == (True, True, True)
        await call.check_preparation()
        assert (call.provider_closed, call.renewing, call.resume) == (True, True, True) and call.preparing is None
    asyncio.run(exercise())


def openai_done(wire, status, details):
    wire.begin()
    wire.put({'type': 'response.done', 'response': {'id': wire.active, 'status': status, 'status_details': details,
              'usage': wire.usage(), 'output': []}})
    wire.active = ''


def test_an_incomplete_openai_answer_settles_and_the_session_serves_the_next_turn(host_world, monkeypatch):
    """An output limit ends an answer, not the call: usage settles once, and the next turn is answered on the same
    connection; nothing says the provider ended it."""
    async def scenario():
        async with stack(host_world, monkeypatch, 'openai') as run:
            wire = run.wire
            openai_done(wire, 'incomplete', {'type': 'incomplete', 'reason': 'max_output_tokens'})
            await run.quiet()
            run.provider.script.append(('say', 'Synthetic answer after an incomplete one.'))
            await run.owner_says('Synthetic owner words after the cut answer.')
            await run.wait(lambda: 'Synthetic answer after an incomplete one.' in wire.spoken)
            await run.quiet()
            assert len(run.provider.connections) == 1 and not run.running.done()
        assert run.result[1]['execution_status'] == 'ok', run.result
    asyncio.run(scenario())


def test_a_failed_openai_answer_ends_with_the_engines_safe_code(host_world, monkeypatch):
    """``failed`` settles usage, then ends with the engine's code only (its message may echo credentials), never
    "provider ended the live connection": no close was sent."""
    async def scenario():
        async with stack(host_world, monkeypatch, 'openai') as run:
            openai_done(run.wire, 'failed', {'type': 'failed', 'error': {
                'type': 'server_error', 'code': 'synthetic_rejected', 'message': 'secret-looking text sk-123'}})
            await run.wait(run.running.done)
        words = run.result[0]
        assert 'OpenAI failed its answer (synthetic_rejected)' in words and 'provider ended' not in words, words
        assert 'sk-123' not in json.dumps(run.result)
    asyncio.run(scenario())


def test_a_failed_candidate_is_settled_unless_the_incumbent_cannot_serve(host_world):
    """A candidate that fails to open leaves a serving incumbent in charge (no switch, latched); an incumbent wedged
    behind an unanswered language update, or one already lost, cannot serve, so its switch stays compulsory."""
    from types import SimpleNamespace
    from skills.live_conversation.driver import _Call
    async def exercise():
        for wedged, lost in ((False, False), (True, False), (False, True)):
            call = _Call(host_world.host)
            call.session = SimpleNamespace(language_update_unanswered=wedged, selected=None)
            call.wedged = (call.session, None) if wedged else None  # its language wait expired unanswered
            call.provider_closed = lost
            call.delivered_catalog = tuple(host_world.host.schemas)
            attempt = call.open_attempt = object()
            async def no_route():
                raise OSError(65, 'No route to host')
            call.renewing, call.preparing = True, asyncio.create_task(no_route())
            await asyncio.gather(call.preparing, return_exceptions=True)
            await call.check_preparation()
            assert call.preparing is None and call.renewing is (wedged or lost), (wedged, lost)
            assert call.open_attempt is (attempt if wedged or lost else None)
            assert (call.failed_preparation_revision is not None) is not (wedged or lost), 'only a settled one latches'
    asyncio.run(exercise())


@pytest.mark.parametrize('native_resume', [False, True], ids=['fresh-fit', 'native-resume'])
def test_a_renewal_asked_while_a_refused_fit_is_settled_is_not_left_without_a_candidate(host_world, native_resume):
    """During catalog rollback, mail cannot start a fresh fit without a candidate behind it. A native resume can start
    without one and must not inherit the refused fit's wait. The refusal latches against the measured structure."""
    from ouroboros.contracts.realtime import RealtimeSetupError
    from skills.live_conversation.driver import _Call
    host = host_world.host
    async def exercise():
        call = _Call(host)
        entered, release = asyncio.Event(), asyncio.Event()
        async def slow_rollback(rejected, delivered, revision):
            entered.set()
            await release.wait()
        host.restore_serving_catalog = slow_rollback
        call.delivered_catalog = tuple(host.schemas)
        measured = ('the structure the fit saw',)
        async def refused():
            error = RealtimeSetupError('context_capacity', 'synthetic refusal')
            error.source_revision, error.source_snapshot = host._history_version, measured
            error.proposed_schemas = list(host.schemas)
            raise error
        call.renewing, call.preparing_snapshot = True, ('the structure at the request',)
        call.open_attempt = object()
        call.preparing = asyncio.create_task(refused())
        await asyncio.gather(call.preparing, return_exceptions=True)
        settling = asyncio.create_task(call.check_preparation())
        await entered.wait()
        host._context_changed()  # the typed row that arrives meanwhile
        try:
            if native_resume:
                call.request_renewal(resuming=True)  # no ahead candidate is required for a native resume
            else:
                assert call.request_renewal() is False, 'no fresh renewal without a candidate behind it'
        finally:
            release.set()
        await settling
        assert call.preparing is None and call.renewing is native_resume and call.resume is native_resume
        assert call.open_attempt is None, 'the refused fit retired before the rollback yielded'
        assert call.failed_preparation_snapshot == measured
    asyncio.run(exercise())


@pytest.mark.parametrize('owed', [True, False], ids=['tool-output-pending', 'quiet-moment'])
@pytest.mark.parametrize('engine', ['openai', 'gemini'])
def test_the_beyond_window_fact_never_rides_with_what_the_engine_is_about_to_answer(host_world, monkeypatch, engine, owed):
    """Paid run EM1 (E1): the receipt that first crossed the window also requested set_call_languages; the fact went out
    with that call's result and the engine's answer to the result spoke it to the person. While a requested call, its
    result or an owed answer is pending the fact waits; the batch that settles them tells it, silently, after that answer
    was spoken. In a quiet moment it goes at once, and silently. Either way it is told once."""
    async def scenario():
        async with stack(host_world, monkeypatch, engine) as run:
            wire = run.wire
            monkeypatch.setattr(run.host, 'renewal_due', lambda: False)  # this test is about the fact, not a refit
            log, send = [], wire.send

            async def recording(raw):
                log.append((json.loads(raw), len(wire.spoken)))
                await send(raw)
            monkeypatch.setattr(wire, 'send', recording)
            wire.prompt = run.host.model.facts.conversation_window_tokens + 5000  # the next receipt is past the window
            fact = "crossed this engine's declared window"
            if owed:
                wire.tool('edge-lang', 'set_call_languages', {'languages': ['ru-RU']})
            else:
                run.provider.script.append(('say', 'A short answer past the window.'))
                await run.owner_says('A short question.')
            await run.wait(lambda: any(fact in json.dumps(event) for event, _ in log), 60)
            await run.quiet()
            await asyncio.sleep(.2)
            [(at, spoken_then)] = [(n, s) for n, (event, s) in enumerate(log) if fact in json.dumps(event)]
            if owed:
                [output_at] = [n for n, (event, _) in enumerate(log) if 'toolResponse' in event
                               or event.get('item', {}).get('type') == 'function_call_output']
                assert at > output_at and spoken_then > log[output_at][1], 'the answer to the result was spoken first'
            assert len(wire.spoken) == spoken_then, 'the fact asked for no answer of its own'
            assert not any(event.get('type') == 'response.create' for event, _ in log[at:]), log[at:]
            assert sum(fact in str(row.get('content')) for row in run.host.messages) == 1
        assert run.result[1]['execution_status'] == 'ok', run.result
    asyncio.run(scenario())


def _past_the_window(run, monkeypatch):
    """One incumbent past its declared window on every following receipt (the fact, not a refit, is under test)."""
    monkeypatch.setattr(run.host, 'renewal_due', lambda: False)
    run.wire.prompt = run.host.model.facts.conversation_window_tokens + 5000
    return run.wire.prompt


def _told(rows):
    return sum("crossed this engine's declared window" in json.dumps(row, ensure_ascii=False) for row in rows)


@pytest.mark.parametrize('settles_under', [True, False], ids=['chain-ends-under-the-window', 'chain-ends-above'])
def test_a_crossing_during_a_tool_chain_is_recorded_at_once_and_told_once_when_it_ends(host_world, monkeypatch,
                                                                                        settles_under):
    """E1 round 2 (EDGEREV E1 Astra 2): three tool receipts past the window, then a spoken answer that settles the chain,
    under the window or not. The crossing is in the room once from its first receipt; the wire hears it once, after the
    chain, never with a result whose answer the engine is about to speak."""
    async def scenario():
        async with stack(host_world, monkeypatch, 'openai') as run:
            high = _past_the_window(run, monkeypatch)
            wire, final, say = run.wire, 'The three synthetic tool calls have finished.', run.wire.say

            def final_say(words, **kwargs):
                if words == final and settles_under:
                    wire.prompt = run.host.model.facts.conversation_window_tokens - 1000
                return say(words, **kwargs)
            monkeypatch.setattr(wire, 'say', final_say)
            for cid in ('e1-two', 'e1-three'):
                run.provider.script.append(('tool', cid, 'set_call_languages', {'languages': ['ru-RU']}))
            run.provider.script.append(('say', final))
            wire.tool('e1-one', 'set_call_languages', {'languages': ['ru-RU']})
            await run.wait(lambda: _told(run.host.messages) == 1, 30)
            assert len(wire.outputs) < 3 or final not in wire.spoken, 'recorded from the first crossing, not the end'
            await run.wait(lambda: final in wire.spoken and _told(wire.sent) == 1, 30)
            await run.quiet()
            assert (_told(run.host.messages), _told(wire.sent)) == (1, 1)
            last_output = max(n for n, event in enumerate(wire.sent) if event.get('item', {}).get('type') == 'function_call_output')
            assert next(n for n, event in enumerate(wire.sent) if _told([event])) > last_output
            # Delivered after later receipts (one of them under the window), it still names the receipt it measured.
            [told] = [json.dumps(event, ensure_ascii=False) for event in wire.sent if _told([event])]
            assert f"{high:,} tokens by the engine's own count on a completed answer's receipt that first crossed" in told
        assert run.result[1]['execution_status'] == 'ok', run.result
    asyncio.run(scenario())


def test_a_crossing_on_a_terminal_receipt_is_still_recorded(host_world, monkeypatch):
    """E1 round 2 (EDGEREV E1 Astra 2): the receipt that crosses the window ends its connection (a failed answer): the
    room still records the crossing once."""
    async def scenario():
        async with stack(host_world, monkeypatch, 'openai') as run:
            _past_the_window(run, monkeypatch)
            run.wire.begin()
            run.wire.complete(status='failed')
            await run.wait(run.running.done, 20)
            assert _told(run.host.messages) == 1
    asyncio.run(scenario())


def test_an_obligation_that_clears_locally_lets_the_waiting_fact_go(host_world, monkeypatch):
    """E1 round 2 (EDGEREV E1 Astra 3): on Gemini a silent look's result retires the last owed call with no further
    native event; the recorded crossing still reaches the wire once, without waiting for an unrelated event."""
    import threading
    async def scenario():
        async with stack(host_world, monkeypatch, 'gemini') as run:
            _past_the_window(run, monkeypatch)
            wire, send, written = run.wire, run.wire.send, threading.Event()

            async def silent_peer(raw):
                frame = json.loads(raw)
                rows = frame.get('toolResponse', {}).get('functionResponses', [])
                if rows and all(row.get('scheduling') == 'SILENT' for row in rows):
                    wire.sent.append(frame)
                    wire.outputs.update({row['id']: row['response'] for row in rows})
                    written.set()
                    return  # no model turn is asked for; the socket stays open and says nothing more
                await send(raw)
            monkeypatch.setattr(wire, 'send', silent_peer)
            wire.tool('e1-silent', 'attend', {'see': 'asked', 'look': False, 'revisit_after_s': None})
            await run.wait(lambda: written.is_set() and not run.call.issued, 20)
            await run.wait(lambda: _told(wire.sent) == 1, 20)
            assert _told(run.host.messages) == 1
        assert run.result[1]['execution_status'] == 'ok', run.result
    asyncio.run(scenario())


def test_an_offer_waiting_for_quiet_is_answered_before_the_fact_is_written(host_world, monkeypatch):
    """E1 round 2 (EDGEREV E1 Opus F2, his probe's shape): an offer (the owner started showing the screen) waits for
    quiet while the answer whose receipt crosses the window still plays. The offer is owed an answer: the fact is written
    after the offer and its answer request, never just before them."""
    import base64

    async def scenario():
        async with stack(host_world, monkeypatch, 'openai') as run:
            monkeypatch.setattr(run.host, 'renewal_due', lambda: False)
            await run.quiet()
            wire, offer = run.wire, 'The owner started showing the screen.'
            wire.prompt = run.host.model.facts.conversation_window_tokens + 5000
            item = wire.begin()  # answer R plays
            wire.spoken.append('Answer R.')
            wire.put({'type': 'response.output_audio.delta', 'response_id': wire.active, 'item_id': item,
                      'delta': base64.b64encode(b'\x01\x00' * 480).decode()})
            await run.wait(lambda: run.call.response_open)
            # What share_fact queues when the owner starts sharing, on the call's own loop (its locks live there).
            await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(run.call.offer_fact(offer), run.call.writer.get_loop()))
            wire.put({'type': 'response.output_audio_transcript.done', 'item_id': item, 'transcript': 'Answer R.'})
            wire.complete()  # R's receipt, the first past the window
            await run.wait(lambda: _told(wire.sent) == 1 and any(offer in json.dumps(e) for e in wire.sent), 60)
            await run.quiet()
            offered = next(n for n, e in enumerate(wire.sent) if offer in json.dumps(e))
            asked = next(n for n, e in enumerate(wire.sent) if n > offered and e.get('type') == 'response.create')
            fact = next(n for n, e in enumerate(wire.sent) if _told([e]))
            assert offered < asked < fact, (offered, asked, fact)
        assert run.result[1]['execution_status'] == 'ok', run.result
    asyncio.run(scenario())


def test_a_look_the_mind_asked_for_that_is_due_is_answered_before_the_fact_is_written(host_world, monkeypatch):
    """E1 (E1REV2 Astra 2, her schedule): the mind asked attend to offer it a look in two seconds; the look falls due
    while the answer whose receipt crosses the window still plays. That look is owed an answer before the silent fact:
    the wire carries the look, its response request, then the fact."""
    async def scenario():
        async with stack(host_world, monkeypatch, 'openai') as run:
            wire, call = run.wire, run.call
            cid, look = 'ask-revisit', 'This is the look you asked to be offered'
            wire.tool(cid, 'attend', {'see': 'asked', 'look': False, 'revisit_after_s': 2})
            await run.wait(lambda: cid in wire.outputs and not call.issued, 12)
            _past_the_window(run, monkeypatch)
            wire.begin()
            await run.wait(lambda: call.response_open and call.attention.revisit_due(), 12)
            begin = len(wire.sent)
            wire.complete()
            await run.wait(lambda: _told(wire.sent[begin:]) and any(look in json.dumps(e) for e in wire.sent[begin:])
                           and any(e.get('type') == 'response.create' for e in wire.sent[begin:]), 15)
            await run.quiet()
            order = ['look' if look in json.dumps(e) else 'fact' if _told([e]) else 'response.create'
                     for e in wire.sent[begin:] if look in json.dumps(e) or _told([e]) or e.get('type') == 'response.create']
            assert order == ['look', 'response.create', 'fact'], order
        assert run.result[1]['execution_status'] == 'ok', run.result
    asyncio.run(scenario())
