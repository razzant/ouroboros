"""A slow provider line for the live call stack. Real websocket bytes cross loopback unchanged.

The shaper replaces the provider connection's transport right after the websocket handshake, before
`JsonSession.connect_wire` wraps that transport in its own byte counter: the session counts what it writes and
this line carries it at `rate`, so setup, audio, pictures, pings and the close all share one serial link.

A real kernel send buffer absorbs a picture and the speech behind it without blocking the writer, so speech
queues on the line behind the picture, where the session's pings see it. The shaper therefore pauses the writer
only far beyond any picture (`buffer`), not at asyncio's 64 KiB high-water mark. A fixed one-way `delay` per
direction stands for a real route's round trip: the provider receives each byte `delay` after the line could
carry it, and the client reads the provider's bytes (pongs included) `delay` after they arrive.
"""
import asyncio
from collections import deque
from contextlib import asynccontextmanager

TICK_S = 0.005  # bytes leave in slices of this much line time: speech interleaves only between messages anyway


class LimitedTransport:
    def __init__(self, connection, rate, *, delay=0.0, buffer=4 * 1024 * 1024):
        self.connection, self.native = connection, connection.transport
        self.rate, self.delay, self.buffer = rate, delay, buffer
        self.loop = asyncio.get_running_loop()
        self.queue = deque()   # [time the bytes may start, bytes]
        self.queued = 0
        self.worker = None
        self.paused = False
        self.ending = None     # 'eof' or 'close', deferred until what was written before it has crossed
        # Only this line decides when the writer waits: the loopback socket under it never pushes back.
        self.native.set_write_buffer_limits(high=1 << 30)
        # The session's audio writes, in order, and how late each reached the provider.
        self.audio_written = deque()
        self.lateness = []     # (written at, seconds from the session's write to the provider's receipt)
        self.inbound = deque()
        self.reading = None
        if delay:
            self._delay_reading()
        # This line runs on the call's own event loop: when that loop is blocked, the line stands still too, and
        # so does speech. The heartbeat says how long it stood, so such a stall is not read as the line's.
        self.beat, self.stalls = self.loop.time(), []
        self.heart = self.loop.create_task(self._heartbeat())

    async def _heartbeat(self):
        while True:
            await asyncio.sleep(0.05)
            now = self.loop.time()
            if now - self.beat > 0.25:
                self.stalls.append((self.beat, round(now - self.beat, 3)))
            self.beat = now

    def __getattr__(self, name):
        return getattr(self.native, name)

    # -- the client's side of the line -----------------------------------------------------------------
    def get_write_buffer_size(self):
        return self.queued + self.native.get_write_buffer_size()

    def get_write_buffer_limits(self):
        return self.buffer // 2, self.buffer

    def is_closing(self):
        return self.ending is not None or self.native.is_closing()

    def write(self, data):
        if self.native.is_closing():
            return
        self.queue.append([self.loop.time() + self.delay, memoryview(bytes(data))])
        self.queued += len(data)
        if not self.paused and self.queued > self.buffer:
            self.paused = True
            self.connection.pause_writing()
        self._wake()

    def write_eof(self):
        self.ending = self.ending or 'eof'
        self._wake()

    def can_write_eof(self):
        return self.native.can_write_eof()

    def close(self):
        self.ending = 'close'
        self._wake()

    def abort(self):
        self.queue.clear()
        self.queued = 0
        self.native.abort()

    def _wake(self):
        if self.worker is None or self.worker.done():
            self.worker = self.loop.create_task(self._carry())

    async def _carry(self):
        free = self.loop.time()  # when the line finishes what it already carries
        while self.queue:
            entry = self.queue[0]
            start = max(free, entry[0])
            count = min(len(entry[1]), max(1, int(self.rate * TICK_S)))
            free = start + count / self.rate
            # The virtual clock keeps the average rate exact when the loop wakes late.
            await asyncio.sleep(max(0.0, free - self.loop.time()))
            if self.native.is_closing():
                self.queue.clear()
                self.queued = 0
                break
            self.native.write(entry[1][:count])
            self.queued -= count
            if count == len(entry[1]):
                self.queue.popleft()
            else:
                entry[1] = entry[1][count:]
            if self.paused and self.queued <= self.buffer // 2:
                self.paused = False
                self.connection.resume_writing()
        if self.paused:
            self.paused = False
            self.connection.resume_writing()
        if self.ending and not self.queue and not self.native.is_closing():
            self.native.write_eof() if self.ending == 'eof' else self.native.close()

    # -- the provider's side, read back ---------------------------------------------------------------
    def _delay_reading(self):
        """The provider's bytes reach the client `delay` late, in order, end of stream included."""
        connection = self.connection
        received, eof, lost = connection.data_received, connection.eof_received, connection.connection_lost

        def deliver():
            self.reading = None
            now = self.loop.time()
            while self.inbound and self.inbound[0][0] <= now + 1e-4:
                _, kind, value = self.inbound.popleft()
                try:
                    received(value) if kind == 'data' else eof() if kind == 'eof' else lost(value)
                except Exception:  # noqa: BLE001 - bytes that arrive after the end are the end's business
                    pass
            if self.inbound:
                self.reading = self.loop.call_at(self.inbound[0][0], deliver)

        def later(kind, value=None):
            self.inbound.append((self.loop.time() + self.delay, kind, value))
            if self.reading is None:
                self.reading = self.loop.call_at(self.inbound[0][0], deliver)

        connection.data_received = lambda data: later('data', bytes(data))
        connection.eof_received = lambda: later('eof')  # None: the socket closes, its loss arrives in turn
        connection.connection_lost = lambda exc: later('lost', exc)

    # -- how late is the microphone ---------------------------------------------------------------------
    def audio_arrived(self, at):
        """The provider just received the next audio message of this socket."""
        if self.audio_written:
            written = self.audio_written.popleft()
            self.lateness.append((written, at - written))

    async def finish(self):
        # Reading is left to run out: the close handshake and the socket's loss still arrive through it.
        self.heart.cancel()
        if self.worker:
            self.worker.cancel()
            await asyncio.gather(self.worker, return_exceptions=True)


def _audio(payload):
    return isinstance(payload, dict) and (payload.get('type') == 'input_audio_buffer.append'
                                          or 'audio' in payload.get('realtimeInput', {}))


def limit_connector(monkeypatch, rate, *, compression, delay=0.0):
    """Every provider socket of the call goes over its own `LimitedTransport`; returns the list of links.

    `compression` is what the real service negotiates: None for Gemini, 'deflate' for OpenAI (measured
    2026-12-03). Patch before `tests._live_stack.stack`, which wraps whatever connector it finds.
    """
    from websockets.asyncio import client
    from ouroboros import realtime_session

    if compression is None:
        original = client.connect
        monkeypatch.setattr(client, 'connect', lambda *args, **kwargs: original(*args, **{**kwargs, 'compression': None}))
    native = realtime_session.connect_provider
    links = []

    @asynccontextmanager
    async def connect(uri, *, headers):
        async with native(uri, headers=headers) as connection:
            # Installed here, before `connect_wire` receives the connection: the session's counter wraps this line.
            link = LimitedTransport(connection, rate, delay=delay)
            connection.transport = connection._test_line = link
            links.append(link)
            try:
                yield connection
            finally:
                await link.finish()

    monkeypatch.setattr(realtime_session, 'connect_provider', connect)

    write = realtime_session.JsonSession.write

    async def stamped(self, payload, **kwargs):
        # Stamped as the session asks to write, before its lock: waiting behind a picture is lateness too.
        link = getattr(self.ws, '_test_line', None)
        if link is not None and _audio(payload):
            link.audio_written.append(link.loop.time())
        return await write(self, payload, **kwargs)

    monkeypatch.setattr(realtime_session.JsonSession, 'write', stamped)
    return links


def link_of(links, websocket):
    """The link whose client end is the provider-side `websocket`'s peer."""
    peer = websocket.remote_address[:2]
    return next((link for link in links if link.connection.local_address[:2] == peer), None)
