"""Mechanical JSON websocket lifetime shared by in-process provider packages.

No provider grammar, context selection, resumption policy, pricing or credential
lookup lives here. The host leases this entire object through close, including
a connection that was interrupted before it finished opening.
"""
from __future__ import annotations

import asyncio
import copy
import json
import string

from ouroboros.contracts.realtime import RealtimeSetupError, canonical_json


def connect_provider(uri, *, headers):
    """Share flow control for data, keepalive and automatic control frames.

    The asyncio connection owns one drain waiter per writer and removes it on
    cancellation. Legacy's single waiter races with ping/pong even when our JSON
    sends are locked. Keep native heartbeat detection and the prior direct route.
    """
    from websockets.asyncio.client import connect

    # A dead-socket bound for the opening handshake, not a timing judgment: on 28.10 a loaded Mac
    # needed more than 10 s and a call failed to start (owner 3A: wait up to 30 s).
    return connect(uri, additional_headers=headers, proxy=None,
                   open_timeout=30, close_timeout=3, max_size=None,
                   ping_interval=20, ping_timeout=20)


async def joined(awaitable):
    """Settle owned work, then propagate cancellation of its waiter."""
    task = asyncio.ensure_future(awaitable)
    cancelled = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            cancelled = exc
    # Not a second result(): it resets the error's traceback, which the first awaiter of the same task still
    # carries (from CPython 3.11 its re-raise reads it), so its report would point here, not at the error.
    error = None if task.cancelled() else task.exception()
    if error is not None:
        raise error
    result = task.result()
    if cancelled is not None:
        raise cancelled
    return result


# A refused websocket handshake, typed for the owner: a wrong or revoked key, a quota, an outage.
_HANDSHAKE_REFUSALS = {401: "authentication", 403: "authentication", 429: "rate_limit"}


def transport_loss(error):
    """Wire termination, not a provider refusal. RFC 6455 / IANA close codes.

    No received close frame means the network/heartbeat failed. 1011 alone is
    ambiguous (Google also uses it for depleted credit), so only its exact
    neutral internal-error/expiry sentences qualify; never match keywords in
    arbitrary provider text. Error events and failed responses stay typed.
    """
    received = getattr(error, "rcvd", None)
    if received is None:
        return True
    return received.code in {1000, 1001, 1005, 1006, 1012, 1013, 1014} or (
        received.code == 1011 and (not received.reason.strip()
            or received.reason.strip().rstrip(string.punctuation).casefold() in {
                "internal error encountered", "deadline expired", "deadline expired before operation could complete"}))


class _Counted:
    """The connection's transport with its written bytes counted: websocket bytes before TLS."""

    def __init__(self, transport):
        self._transport, self.sent = transport, 0

    def __getattr__(self, name):
        return getattr(self._transport, name)

    def write(self, data):
        self.sent += len(data)
        self._transport.write(data)


class JsonSession:
    # Providers may hold native transcription/boundary work after generation
    # stops. The feature waits for that work before replacing a connection.
    renewal_ready = True

    def __init__(self, selected, options, *, connect, observe):
        self.selected, self.options = selected, options
        self.connect, self.observe = connect, observe
        self.ws = self.connection = None
        self._send_lock = asyncio.Lock()
        # What the socket itself can tell about the line (razzant/ouroboros#2466): the bytes of the last write as
        # they went out, the route's round trip, and how long a fenced write held everything behind it. The live
        # feature's host sets `line` before the opening; without it, or on a transport that cannot ping, every
        # write is today's write and nothing extra is on the wire.
        self.line = None
        self.wrote = 0
        self._counter = None
        self._round_trips = []
        self.held_context_rows = json.loads(getattr(selected, "messages_json", "[]"))
        self.response_context_rows = {}

    def hold_context(self, rows):
        """Adapter delivery boundary, after a successful native write, never on queueing."""
        self.held_context_rows.extend(copy.deepcopy(list(rows)))

    def capture_response_context(self, response_id):
        # Snapshot before a turn-complete handler releases queued updates. Those
        # later writes cannot borrow the answer that just ended as exposure.
        self.response_context_rows[response_id] = list(self.held_context_rows)

    def hold_tool_call(self, call_id, name, arguments):
        self.hold_context([{'role': 'assistant', 'content': '', 'tool_calls': [
            {'id': call_id, 'type': 'function', 'function': {'name': name, 'arguments': arguments}}]}])

    async def connect_wire(self):
        self.connection = self.connect(self.selected.model)
        try:
            self.ws = await self.connection.__aenter__()
        except Exception as exc:  # noqa: BLE001 - only the handshake status is read; anything else keeps its type
            status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
            code = _HANDSHAKE_REFUSALS.get(status) or ("engine_unavailable" if type(status) is int and status >= 500 else None)
            if code is None:
                raise
            raise RealtimeSetupError(code, f"the voice service answered the connection with HTTP {status}") from exc
        transport = getattr(self.ws, "transport", None)
        # Only where the live feature keeps a line: every other session's socket carries exactly what it did.
        if self.line is not None and transport is not None and callable(getattr(self.ws, "ping", None)):
            self._counter = self.ws.transport = _Counted(transport)
            # One lone ping, written here and now so that nothing of the opening is ahead of it: the round trip
            # before anything else is on the line. Nobody waits for its pong.
            (await self.ws.ping()).add_done_callback(
                lambda pong: None if pong.cancelled() or pong.exception() is not None
                else self._round_trip(pong.result()))

    def _round_trip(self, seconds):
        self._round_trips = [*self._round_trips[-1:], seconds]

    @property
    def round_trip(self):
        """The smaller of the two latest readings: queued bytes and jitter only ever add to one."""
        return min(self._round_trips, default=0.0)

    @property
    def compresses(self):
        """Whether this socket negotiated per-message deflate (OpenAI does, Gemini does not; measured 2026-12-03)."""
        return bool(getattr(getattr(self.ws, "protocol", None), "extensions", None))

    async def write(self, payload, *, snapshot=None):
        """Return an optional write-boundary snapshot only after a successful send."""
        raw = canonical_json(payload)
        async with self._send_lock:
            state = snapshot() if snapshot is not None else None
            self.observe("send", raw)
            before = self._counter.sent if self._counter is not None else 0
            await self.ws.send(raw)
            self.wrote = self._counter.sent - before if self._counter is not None else len(raw)
            return state

    @property
    def fences(self):
        """This socket can measure its own writes, and the feature asked it to."""
        return self.line is not None and self._counter is not None

    async def write_opening(self, payload):
        """The opening's largest message: what the line shows before any picture. Nothing waits for the report."""
        if not self.fences:
            return await self.write(payload)
        line = self.line
        return await self.fenced(payload, lambda wire, hold, trip: line.opened(wire, hold, trip) if wire else None)

    async def write_picture(self, payload, *, snapshot=None):
        """A message that carries a picture: its hold on the line is measured and reported to the feature."""
        if not self.fences:
            return await self.write(payload, snapshot=snapshot)
        line = self.line
        return await self.fenced(payload, lambda wire, hold, trip: line.lost() if wire is None
                                 else line.sampled(wire, hold, trip), launch=line.launched, snapshot=snapshot)

    def heard(self, seconds):
        """The audio message just written carried this much sound: what the microphone costs this line."""
        if self.line is not None:
            self.line.heard(self.wrote, seconds)

    async def fenced(self, payload, report, *, launch=None, snapshot=None):
        """Write between two pings and report how long the line was held: `report(wire, hold, round_trip)`.

        A websocket answers pings in order, so the second pong returns only after every byte of this message has
        reached the far end, through any queue on the way; the first returns as soon as what was already queued
        has. The time between them is this message's own. Nothing here waits for a pong: the report comes later,
        exactly once, as `report(None, None, None)` when the write or the socket failed. `launch` is called under the
        lock just before the first ping: every write it counted is reported.
        """
        if self._counter is None:
            return await self.write(payload, snapshot=snapshot)
        raw = canonical_json(payload)
        loop = asyncio.get_running_loop()
        answered, wire, failed = {}, 0, False

        def receipt(name, written, pong):
            # The library stamps a pong as it arrives and resolves its waiter to the round trip, so the receipt
            # is the ping's own writing time plus that: this callback may run long after (a large write keeps
            # `send` waiting for the socket while the first pong is already back).
            answered[name] = (None if pong is None or pong.cancelled() or pong.exception() is not None
                              else written + pong.result())
            if len(answered) < 2:
                return
            if failed or None in answered.values():
                report(None, None, None)  # the write or the socket failed: no measurement
                return
            apart, trip = answered["second"] - answered["first"], answered["first"] - began
            if apart >= 0.001:  # answered apart: the first is a round trip, the gap is the hold
                self._round_trip(trip)
                hold = apart
            else:  # answered together: a fast line, or a peer that answered only its latest ping
                if self._round_trips and trip < self.round_trip:
                    self._round_trip(trip)  # such a reading can lower a known round trip, never seed or raise one
                hold = max(answered["second"] - began - self.round_trip, 0.0)
            report(wire, hold, self.round_trip)

        launched = armed = False
        try:
            async with self._send_lock:
                state = snapshot() if snapshot is not None else None
                self.observe("send", raw)
                if launch is not None:
                    launch()  # counted here, under the lock: a writer cancelled while waiting for it launched nothing
                launched = True
                began = loop.time()
                first = await self.ws.ping()
                first.add_done_callback(lambda pong: receipt("first", began, pong))
                armed = True  # from here a second receipt settles the report, whatever becomes of the write
                try:
                    before = self._counter.sent
                    await self.ws.send(raw)
                    self.wrote = wire = self._counter.sent - before
                except BaseException:
                    failed = True
                    raise
                finally:
                    closing = loop.time()
                    try:
                        second = await self.ws.ping()
                    except BaseException:  # the socket is gone; the write's own error already tells the caller
                        receipt("second", closing, None)
                        if not failed:
                            raise
                    else:
                        second.add_done_callback(lambda pong: receipt("second", closing, pong))
        except BaseException:
            if launched and not armed:
                report(None, None, None)
            raise
        return state

    async def read(self):
        raw = await self.ws.recv()
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        self.observe("receive", raw)
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise RealtimeSetupError("wire", "provider event must be an object")
        if "error" in value and not self.is_benign_error(value):
            # Raw evidence is retained in the task. Provider text may echo credentials;
            # it never crosses the owner UI as a formatted exception.
            raise RealtimeSetupError("provider_error", "provider refused a live event; see the task evidence")
        return value

    async def timed_read(self, timeout):
        """A metered read owns its child even when completion races cancellation.

        Python 3.10 wait_for can return a completed child's value after its
        caller was cancelled. A connection reader must instead finish teardown.
        """
        pending = asyncio.create_task(self.read())
        try:
            done, _ = await asyncio.wait({pending}, timeout=timeout)
            if not done:
                raise asyncio.TimeoutError
            return pending.result()
        finally:
            pending.cancel()
            await joined(asyncio.gather(pending, return_exceptions=True))

    def is_benign_error(self, event):
        """Only a provider can recognize an expected error for its own request."""
        return False

    def final_captions(self):
        """Known but unfinished text at actual teardown; no new wire work."""
        return []

    async def close(self):
        connection, self.connection = self.connection, None
        try:
            if connection is not None:
                await joined(connection.__aexit__(None, None, None))
        finally:
            self.ws = None
