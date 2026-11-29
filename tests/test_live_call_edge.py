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


@pytest.mark.xfail(strict=True, reason='EP3: the host ends the call on its own estimate (repaired in this branch)')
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
        assert run.result[1]['execution_status'] == 'ok', run.result
    asyncio.run(scenario())


@pytest.mark.xfail(strict=True, reason='EP3: the host ends the call on its own estimate (repaired in this branch)')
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
