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
from contextlib import contextmanager
from contextvars import ContextVar

from ouroboros.contracts.realtime import RealtimeSetupError, canonical_json

_BEFORE_PROVIDER_CONNECT = ContextVar("before_live_provider_connect", default=None)


@contextmanager
def before_provider_connect(check):
    """Bind the opening owner's last local check without widening a provider's session contract."""
    token = _BEFORE_PROVIDER_CONNECT.set(check)
    try:
        yield
    finally:
        _BEFORE_PROVIDER_CONNECT.reset(token)


def connect_provider(uri, *, headers):
    """Share flow control for data, keepalive and automatic control frames.

    The asyncio connection owns one drain waiter per writer and removes it on
    cancellation. Legacy's single waiter races with ping/pong even when our JSON
    sends are locked. Keep native heartbeat detection and the prior direct route.
    """
    from websockets.asyncio.client import connect

    # A dead-socket bound for the opening handshake, not a timing judgment: on 28.10 a loaded Mac
    # needed more than 10 s and a call failed to start (owner 3A: wait up to 30 s).
    if (check := _BEFORE_PROVIDER_CONNECT.get()) is not None:
        check()  # after the adapter's settings read, before it enters the physical transport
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
    # In-process host checks, bound only to an adapter that declares ``checks_rows_at_write`` (the ``LiveSession``
    # contract): the read of the marked rows one write carries (``write_rows``), and the opening's check with the
    # selected rows it guards, as ``messages_json`` positions (``write_opening_rows``). None reaches a provider payload.
    _before_context_write = None
    _before_opening_write, _opening_unproved = None, frozenset()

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
        # The message of a measured write the socket took before its second ping failed. That write raises the
        # ping's error; ``write_rows`` reads here that what it carried went all the same.
        self._sent_unmeasured = None
        self._round_trips = []
        self.held_context_rows = json.loads(getattr(selected, "messages_json", "[]"))
        self.response_context_rows = {}

    def hold_context(self, rows):
        """Adapter delivery boundary, after a successful native write, never on queueing."""
        self.held_context_rows.extend(copy.deepcopy(list(rows)))

    async def write_rows(self, rows, build, *, picture=False, still=None, sent=None):
        """One native write of ``rows`` from a queued update or an answer's context. ``build(kept)`` makes its payload
        from the rows that go, or returns None to write nothing; the rows written are returned, and the adapter records
        each (``hold_context``) only after that row's own last write. A row an adapter carries in several writes goes
        through here with every one of them: each is its own read, and a part the host no longer allows is not
        written, whatever of the row went before it.

        Rows the host marked (``HOST_TEXT_SHA_KEY``) are read again by its bound check under the send lock, after every
        wait for that lock and after a measured write's first ping: ``build`` runs right after that read, and nothing
        awaits between it and the socket write. ``still()`` is the adapter's own condition for this write, read once
        more after that read (an answer may have begun while it awaited): False with rows the host still allows writes
        nothing and returns None, and those rows wait where the adapter keeps them. A write that carries no marked row
        asks nothing: it is ``write`` (or ``write_picture``) of ``build(rows)``, as before.

        ``sent(kept)`` is the record of a write whose rows are whole in it (``hold_context``): called once the socket
        took the message, so a measured write whose second ping then fails still records what went, and raises that
        ping's error as before. A socket write that failed, or one that carried no row, calls nothing."""
        from ouroboros.context_budget import HOST_TEXT_SHA_KEY

        write, check = self.write_picture if picture else self.write, self._before_context_write
        payload, kept = None, ()

        async def ahead():
            nonlocal payload, kept
            allowed = await check(rows)
            if allowed and still is not None and not still():
                kept = None
                return None
            payload = build(allowed)
            kept = allowed if payload is not None else ()
            return payload
        marked = check is not None and any(isinstance(row.get(HOST_TEXT_SHA_KEY), str) for row in rows)
        if not marked:
            payload = build(rows)
            if payload is None:
                return ()
            kept = rows
        try:
            await (write(None, ahead=ahead) if marked else write(payload))
        except BaseException:
            if payload is not None and self._sent_unmeasured is payload:
                self._sent_unmeasured = None
                if sent is not None and kept:
                    sent(kept)
            raise
        if sent is not None and kept:
            sent(kept)
        return kept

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

    async def write_opening_rows(self, payload, positions=None, *, measured=False, ready=None):
        """One opening write. ``positions`` are the selected rows it carries (``messages_json`` order; None: every one,
        as a setup restating the whole history does, and as a write whose rows are not known). Where the host guards
        one of them (``_opening_unproved``), its check runs under the send lock, after every wait for that lock and
        after a measured write's first ping, as the last await before the socket write: what the opening sealed may
        have gone stale while the socket came up or an earlier write awaited its answer, and then the check raises and
        nothing is written. ``ready()`` runs just before a write that goes (a claim only a written opening may make).
        Any other write is ``write_opening`` (``measured``: the opening's largest message) or ``write``, as before."""
        write = self.write_opening if measured else self.write
        check, guarded = self._before_opening_write, self._opening_unproved
        if check is None or not guarded or (positions is not None and guarded.isdisjoint(positions)):
            if ready is not None:
                ready()
            return await write(payload)

        async def ahead():
            await check()
            if ready is not None:
                ready()
            return payload
        return await write(payload, ahead=ahead)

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

    async def write(self, payload, *, snapshot=None, ahead=None):
        """Return an optional write-boundary snapshot only after a successful send.

        ``ahead`` belongs to this class's checked writes (``write_rows``, ``write_opening_rows``): awaited under the
        send lock as the last await before the socket write, it returns what to write (``payload`` or another) or
        None, and then nothing is written or observed."""
        raw = None if payload is None else canonical_json(payload)
        async with self._send_lock:
            if ahead is not None:
                chosen = await ahead()
                if chosen is None:
                    return None
                if chosen is not payload:
                    raw = canonical_json(chosen)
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

    async def write_opening(self, payload, *, ahead=None):
        """The opening's largest message: what the line shows before any picture. Nothing waits for the report."""
        if not self.fences:
            return await self.write(payload, ahead=ahead)
        line = self.line
        return await self.fenced(payload, lambda wire, hold, trip: line.opened(wire, hold, trip) if wire else None,
                                 ahead=ahead)

    async def write_picture(self, payload, *, snapshot=None, ahead=None):
        """A message that carries a picture: its hold on the line is measured and reported to the feature."""
        if not self.fences:
            return await self.write(payload, snapshot=snapshot, ahead=ahead)
        line = self.line
        return await self.fenced(payload, lambda wire, hold, trip: line.lost() if wire is None
                                 else line.sampled(wire, hold, trip), launch=line.launched, snapshot=snapshot,
                                 ahead=ahead)

    def heard(self, seconds):
        """The audio message just written carried this much sound: what the microphone costs this line."""
        if self.line is not None:
            self.line.heard(self.wrote, seconds)

    async def fenced(self, payload, report, *, launch=None, snapshot=None, ahead=None):
        """Write between two pings and report how long the line was held: `report(wire, hold, round_trip)`.

        A websocket answers pings in order, so the second pong returns only after every byte of this message has
        reached the far end, through any queue on the way; the first returns as soon as what was already queued
        has. The time between them is this message's own. Nothing here waits for a pong: the report comes later,
        exactly once, as `report(None, None, None)` when the write or the socket failed. `launch` is called under the
        lock just before the first ping: every write it counted is reported. ``ahead`` (as in ``write``) is awaited
        after that ping, so no ping stands between it and the socket write; the time it took inside the fence is not
        the line's and leaves the hold, and a write it withholds reports no measurement. A second ping that fails
        after the socket took the message raises its own error, and the message is left in ``_sent_unmeasured``.
        """
        if self._counter is None:
            return await self.write(payload, snapshot=snapshot, ahead=ahead)
        raw = None if payload is None else canonical_json(payload)
        loop = asyncio.get_running_loop()
        answered, wire, failed, paused, going = {}, 0, False, 0.0, payload

        def receipt(name, written, pong):
            # The library stamps a pong as it arrives and resolves its waiter to the round trip, so the receipt
            # is the ping's own writing time plus that: this callback may run long after (a large write keeps
            # `send` waiting for the socket while the first pong is already back).
            answered[name] = (None if pong is None or pong.cancelled() or pong.exception() is not None
                              else written + pong.result())
            if len(answered) < 2:
                return
            if failed or not wire or None in answered.values():
                report(None, None, None)  # the write or the socket failed, or nothing was written: no measurement
                return
            apart, trip = answered["second"] - answered["first"] - paused, answered["first"] - began
            if apart >= 0.001:  # answered apart: the first is a round trip, the gap is the hold
                self._round_trip(trip)
                hold = apart
            else:  # answered together: a fast line, or a peer that answered only its latest ping
                if self._round_trips and trip < self.round_trip:
                    self._round_trip(trip)  # such a reading can lower a known round trip, never seed or raise one
                hold = max(answered["second"] - began - paused - self.round_trip, 0.0)
            report(wire, hold, self.round_trip)

        launched = armed = False
        try:
            async with self._send_lock:
                state = snapshot() if snapshot is not None else None
                if ahead is None:
                    self.observe("send", raw)
                if launch is not None:
                    launch()  # counted here, under the lock: a writer cancelled while waiting for it launched nothing
                launched = True
                began = loop.time()
                first = await self.ws.ping()
                first.add_done_callback(lambda pong: receipt("first", began, pong))
                armed = True  # from here a second receipt settles the report, whatever becomes of the write
                try:
                    if ahead is not None:
                        mark = loop.time()
                        chosen = await ahead()
                        if chosen is None:
                            return None  # nothing is written; the second ping below settles the report
                        if chosen is not payload:
                            raw, going = canonical_json(chosen), chosen
                        self.observe("send", raw)
                        paused = loop.time() - mark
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
                            if wire:  # the message went: only its measurement is lost
                                self._sent_unmeasured = going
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
