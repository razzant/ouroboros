"""Fake host port for the live-call contract tests: no provider, credentials or network.

Shared by the driver, the settlement checks and the label checks. Test modules
that used to import these names from a sibling test module import them here.
"""
import asyncio
from types import SimpleNamespace

from ouroboros import call_protocol as cp
from ouroboros.contracts.live_conversation import LiveConfig, LiveEvent
from ouroboros.contracts.realtime import CatalogModel
from tests._live_wire import Batch


class Hub:
    def __init__(self):
        self.closed = self.ended_by_owner = self.ended_by_ouroboros = False
        self.spec = SimpleNamespace(opened_by=cp.OPENED_BY_OWNER, presence_binding_id='')
        self.events, self.states, self.audio = [], [], []

    def peers(self): return [SimpleNamespace(role=cp.PEER_OWNER, mic=True)]
    def next_event(self, _timeout): return self.events.pop(0) if self.events else None
    def send_state(self, *args): self.states.append(args)
    def set_engine_rates(self, *_args): pass
    def pause_input(self): pass
    def send_caption(self, *_args, **_kwargs): pass
    def send_turn(self, *_args): pass
    def send_activity(self, *_args): pass
    def send_video(self, *_args): pass
    def flush(self): pass
    def play(self, pcm, item): self.audio.append((pcm, item))
    def end_by_ouroboros(self): self.ended_by_ouroboros = True


class Session:
    renewal_ready = True

    def __init__(self):
        self.events = asyncio.Queue()
        self.sent = []

    async def receive(self): return await self.events.get()
    async def send(self, command): self.sent.append(command)
    def final_captions(self): return []
    def emit(self, kind, **data): self.events.put_nowait([LiveEvent(kind, data)])


class Host:
    """No old private host fields/methods exist on this port."""
    def __init__(self):
        self.hub, self.state, self.schemas = Hub(), {}, []
        self.config = LiveConfig(enabled=True, provider='test:engine', voice='test-voice',
                                 instructions='Owner call instructions.', pause='long', interruptions=False,
                                 thinking='high', search=True)
        self.model = CatalogModel('test', 'Test', vision=True, honours=frozenset({'pause', 'interruptions'}))
        self.opening = 'The owner started a call in this room.'
        self.sessions, self.options, self.context, self.usage, self.captions = [], [], [], [], []
        self.due = False
        self.make_session = Session  # a test substitutes its engine double here

    async def check(self): pass
    async def session(self, consume, options):
        self.due = False
        session = self.make_session()
        self.sessions.append(session)
        self.options.append(options)
        return await consume(session)
    async def mailbox(self): return []
    async def tool_batch(self, calls): return Batch()
    async def caption(self, **row): self.captions.append(row)
    async def observe_context(self, row): self.context.append(row)
    def response_started(self, response_id): self.usage.append(('start', response_id))
    def response_done(self, response_id, **values): self.usage.append(('done', response_id, values))
    def renewal_due(self): return self.due
    def context_view_pending(self): return False


async def until(predicate):
    async def wait():
        while not predicate(): await asyncio.sleep(.005)
    await asyncio.wait_for(wait(), 2)


async def started(host, **kwargs):
    from skills.live_conversation.driver import run
    task = asyncio.create_task(run(host, **kwargs))
    await until(lambda: host.sessions or task.done())
    if task.done(): await task
    return task, host.sessions[0]
