"""The provider socket measures its own writes (razzant/ouroboros#2466): a fake websocket, no provider or network.

The fake answers nothing by itself: each pong is a future the test resolves to a latency, exactly as the
websockets library resolves a ping's waiter to the round trip it measured. The event loop's clock is the
test's own, so "when a callback ran" and "when a pong came back" can be told apart.
"""
import asyncio
import json
from types import SimpleNamespace

import pytest

from ouroboros.context_budget import HOST_TEXT_SHA_KEY
from ouroboros.contracts.realtime import RealtimeSetupError, canonical_json
from ouroboros.realtime_session import JsonSession
from skills.live_conversation.uplink import Uplink
from tests._live_wire import Wire

PING = b"\x89\x04ping"  # a ping frame's own bytes: the counter sees them, a message's `wrote` must not


class Transport:
    def __init__(self):
        self.chunks = []

    def write(self, data):
        self.chunks.append(bytes(data))

    def get_extra_info(self, name, default=None):
        return {"peername": ("192.0.2.1", 443)}.get(name, default)


class Socket:
    """A websocket that frames a message as one transport write and leaves every pong to the test."""

    def __init__(self, *, extensions=(), log=None):
        self.transport = Transport()
        self.protocol = SimpleNamespace(extensions=list(extensions))
        self.log = log if log is not None else []
        self.pongs = []
        self.during_send = None  # runs inside send before the message's bytes leave: a slow socket, or a failure

    async def ping(self):
        pong = asyncio.get_running_loop().create_future()
        self.transport.write(PING)
        self.log.append("ping")
        self.pongs.append(pong)
        return pong

    async def send(self, raw):
        self.log.append(json.loads(raw))
        if self.during_send is not None:
            await self.during_send(raw)
        self.transport.write(b"\x81\x7f" + raw.encode())


class PinglessSocket(Socket):
    ping = None


class Connection:
    def __init__(self, socket):
        self.socket = socket

    async def __aenter__(self):
        return self.socket

    async def __aexit__(self, *exc):
        return False


class Line(Uplink):
    """The call's real allowance, with every report it received written down in order."""

    def __init__(self, log=None):
        super().__init__()
        self.calls = log if log is not None else []

    def launched(self):
        self.calls.append(("launched",))
        super().launched()

    def sampled(self, wire, hold, rtt):
        self.calls.append(("sampled", wire, hold, rtt))
        super().sampled(wire, hold, rtt)

    def opened(self, wire, hold, rtt):
        self.calls.append(("opened", wire, hold, rtt))
        super().opened(wire, hold, rtt)

    def lost(self):
        self.calls.append(("lost",))
        super().lost()

    def heard(self, wire, seconds):
        self.calls.append(("heard", wire, seconds))
        super().heard(wire, seconds)


def session_on(socket):
    return JsonSession(SimpleNamespace(model="m"), None, connect=lambda _model: Connection(socket),
                       observe=lambda *_: None)


PICTURE = {"realtimeInput": {"video": {"mimeType": "image/jpeg", "data": "QUJD" * 64}}}
AUDIO = {"realtimeInput": {"audio": {"mimeType": "audio/pcm;rate=16000", "data": "AAAA"}}}


def frame_of(payload):
    return b"\x81\x7f" + canonical_json(payload).encode()


def run(scenario, now=None):
    """Run on a loop whose clock is `now[0]` when given: nothing here sleeps on the clock, so only the session
    reads it."""
    async def wrapped():
        loop = asyncio.get_running_loop()
        if now is not None:
            loop.time = lambda: now[0]
        try:
            return await scenario()
        finally:
            if now is not None:
                del loop.time
    return asyncio.run(wrapped())


async def settle():
    for _ in range(5):
        await asyncio.sleep(0)


async def connected(socket, *, line=None, connect_rtt=None):
    session = session_on(socket)
    session.line = line  # the host sets it before the opening: only then does the socket count and ping
    await session.connect_wire()
    if connect_rtt is not None:
        socket.pongs[0].set_result(connect_rtt)
        await settle()
    return session


async def fence(session, socket, now, *, first, second, sending=0.0):
    """One fenced write that keeps `send` busy for `sending` seconds; its pongs resolve to the given latencies
    only after the write returned. Returns what it reported."""
    reports = []

    async def slow(_raw):
        now[0] += sending

    socket.during_send = slow
    await session.fenced(PICTURE, lambda *values: reports.append(values))
    socket.during_send = None
    socket.pongs[-2].set_result(first)
    socket.pongs[-1].set_result(second)
    await settle()
    return reports


# -- 1. the counter and the connect ping ----------------------------------------------------------------
def test_connect_counts_the_transport_and_writes_one_ping_before_anything_else():
    async def scenario():
        socket = Socket()
        raw_transport = socket.transport
        session = await connected(socket, line=Line())
        assert socket.log == ["ping"], "the connect ping is on the wire before anything of the opening"
        assert socket.transport is not raw_transport, "the session counts at the transport the socket writes to"
        assert socket.transport.get_extra_info("peername") == ("192.0.2.1", 443), "everything else passes through"
        await session.write(PICTURE)
        assert socket.log == ["ping", PICTURE]
        assert raw_transport.chunks[-1] == frame_of(PICTURE)
        assert session.wrote == len(raw_transport.chunks[-1]), "the ping's bytes are not the message's"
        assert session.fences
    run(scenario)


@pytest.mark.parametrize("make", [Wire, PinglessSocket], ids=["no-transport", "no-ping"])
def test_a_socket_that_cannot_ping_writes_every_picture_and_opening_as_a_plain_write(make):
    async def scenario():
        socket, line = make(), Line()
        session = await connected(socket, line=line)
        assert not session.fences
        await session.write_picture(PICTURE)
        await session.write_opening(AUDIO)
        session.heard(0.5)
        if isinstance(socket, Socket):
            assert "ping" not in socket.log
            assert socket.log == [PICTURE, AUDIO]
        else:
            assert [json.loads(canonical_json(row)) for row in socket.sent] == [PICTURE, AUDIO]
        assert session.wrote == len(canonical_json(AUDIO)), "without a counter a write's size is its text"
        assert [call[0] for call in line.calls] == ["heard"], "no fence: nothing launched, opened or sampled"
    run(scenario)


# -- 2. ping, message, ping under the send lock; nothing waits for a pong -------------------------------
def test_a_fenced_write_is_ping_message_ping_and_no_write_lands_between_them():
    async def scenario():
        socket = Socket()
        session = await connected(socket, line=Line())
        gate = asyncio.Event()

        async def held(_raw):
            await gate.wait()

        socket.during_send = held
        reports = []
        picture = asyncio.create_task(session.fenced(PICTURE, lambda *values: reports.append(values)))
        await settle()
        assert socket.log == ["ping", "ping", PICTURE]
        socket.during_send = None
        speech = asyncio.create_task(session.write(AUDIO))
        await settle()
        assert socket.log == ["ping", "ping", PICTURE], "speech waits behind the whole fence"
        gate.set()
        await asyncio.wait_for(asyncio.gather(picture, speech), 1)
        assert socket.log == ["ping", "ping", PICTURE, "ping", AUDIO]
        assert not any(pong.done() for pong in socket.pongs[1:]) and reports == [], "returned with both pongs pending"
    run(scenario)


def test_a_fence_reports_wire_hold_and_round_trip_once_both_pongs_resolve():
    now = [100.0]

    async def scenario():
        socket = Socket()
        session = await connected(socket, line=Line())
        reports = await fence(session, socket, now, first=0.15, second=0.25, sending=0.3)
        assert len(reports) == 1
        wire, hold, trip = reports[0]
        assert wire == len(frame_of(PICTURE)) == session.wrote
        assert hold == pytest.approx(0.4)  # (100.3 + 0.25) - (100.0 + 0.15)
        assert trip == pytest.approx(0.15)
    run(scenario, now)


# -- 3. answered apart: receipts are the ping's writing time plus its own latency -----------------------
def test_a_blocked_send_does_not_stretch_the_first_receipt_to_when_its_callback_ran():
    """Round 4's defect: the first pong was back at 100.146 while `send` held the loop's attention for 8 s."""
    now = [100.0]

    async def scenario():
        socket = Socket()
        line = Line()
        session = await connected(socket, line=line)

        async def blocked(_raw):
            now[0] = 108.0
            socket.pongs[1].set_result(0.146)  # long since back; its callback runs only now, at 108
            await settle()

        socket.during_send = blocked
        await session.write_picture(PICTURE)
        assert not socket.pongs[2].done(), "the picture's write did not wait for its second pong"
        now[0] = 109.0  # and the second callback runs later still
        socket.pongs[2].set_result(100.146 + 8.380 - 108.0)
        await settle()
        (_, wire, hold, trip), = [call for call in line.calls if call[0] == "sampled"]
        assert wire == len(frame_of(PICTURE))
        assert hold == pytest.approx(8.380, abs=0.005)
        assert trip == pytest.approx(0.146) == session.round_trip
    run(scenario, now)


# -- 4. answered together -------------------------------------------------------------------------------
@pytest.mark.parametrize("connect_rtt, first, sending, second, hold, rtt", [
    (None, 0.5, 0.3, 0.2, 0.5, 0.0),       # no round trip known: subtract nothing, seed nothing
    (0.15, 0.5, 0.3, 0.2, 0.35, 0.15),     # a larger reading never raises a known round trip
    (0.3, 0.1, 0.05, 0.05, 0.0, 0.1),      # a smaller one lowers it
    (0.2, 0.2, 0.1, 0.0995, 0.0, 0.2),     # second receipt a hair before the first: floored at zero
], ids=["unknown", "larger", "smaller", "floored"])
def test_pongs_answered_together_read_the_hold_against_the_known_round_trip(connect_rtt, first, sending, second,
                                                                             hold, rtt):
    now = [100.0]

    async def scenario():
        socket = Socket()
        session = await connected(socket, line=Line(), connect_rtt=connect_rtt)
        (report,) = await fence(session, socket, now, first=first, second=second, sending=sending)
        assert report[1] == pytest.approx(hold, abs=1e-6) and report[1] >= 0
        assert report[2] == pytest.approx(rtt) == session.round_trip
    run(scenario, now)


# -- 5. the round trip ----------------------------------------------------------------------------------
def test_the_round_trip_is_the_smaller_of_the_two_latest_readings():
    now = [100.0]

    async def scenario():
        socket = Socket()
        session = await connected(socket, line=Line())
        assert session.round_trip == 0.0
        socket.pongs[0].set_result(0.3)  # the connect ping seeds it
        await settle()
        assert session.round_trip == pytest.approx(0.3)
        readings = []
        for first in (0.2, 0.25, 0.4, 0.5):
            now[0] += 10
            await fence(session, socket, now, first=first, second=first + 0.1, sending=0.05)
            readings.append(session.round_trip)
        assert readings == pytest.approx([0.2, 0.2, 0.25, 0.4])
    run(scenario, now)


# -- 6. failures settle their report once ---------------------------------------------------------------
@pytest.mark.parametrize("fails", ["first", "second", "both"])
def test_a_pong_that_fails_reports_nothing_measured_exactly_once(fails):
    now = [100.0]

    async def scenario():
        socket = Socket()
        session = await connected(socket, line=Line())
        reports = []
        await session.fenced(PICTURE, lambda *values: reports.append(values))
        first, second = socket.pongs[-2:]
        for name, pong in (("first", first), ("second", second)):
            if fails in (name, "both"):
                pong.set_exception(ConnectionError("the socket closed"))  # as the library fails a waiting ping
            else:
                pong.set_result(0.1)
            await settle()
        assert reports == [(None, None, None)]
        for pong in (first, second):  # retrieved, so the loop logs no "exception was never retrieved"
            if pong.done() and not pong.cancelled():
                pong.exception()
    run(scenario, now)


@pytest.mark.parametrize("closes", ["before-the-first-ping", "after-an-answered-first", "before-the-first-answer"])
def test_a_ping_that_cannot_be_written_settles_the_picture_once_and_frees_the_lock(closes):
    async def scenario():
        socket = Socket()
        line = Line()
        session = await connected(socket, line=line)
        ping = socket.ping

        async def closed():
            raise ConnectionError("the socket closed")

        async def answered_at_once():
            pong = await ping()
            pong.set_result(0.1)
            return pong

        async def then_closed(_raw):
            socket.ping = closed

        socket.ping = closed if closes == "before-the-first-ping" else answered_at_once if (
            closes == "after-an-answered-first") else ping
        socket.during_send = then_closed
        try:
            await session.write_picture(PICTURE)
        except ConnectionError:
            pass  # whether the socket's own error reaches the caller is the session's choice; the report is not
        if closes == "before-the-first-answer":
            socket.pongs[-1].set_result(0.1)
        await settle()
        assert line.calls == [("launched",), ("lost",)] and line.flying == 0
        assert not session._send_lock.locked()
    run(scenario)


def test_a_lost_pong_makes_a_picture_lost_and_its_line_no_longer_in_flight():
    async def scenario():
        socket = Socket()
        line = Line()
        session = await connected(socket, line=line)
        await session.write_picture(PICTURE)
        assert line.flying == 1
        socket.pongs[-2].set_exception(ConnectionError("closed"))
        socket.pongs[-1].set_exception(ConnectionError("closed"))
        await settle()
        assert [call[0] for call in line.calls] == ["launched", "lost"] and line.flying == 0
        for pong in socket.pongs[-2:]:
            pong.exception()
    run(scenario)


def test_a_send_that_fails_propagates_frees_the_lock_and_is_settled_but_never_measured():
    """A refused or cancelled write on a socket still alive: both pongs return, and must not read as a zero-byte
    write that held the line (which would pause every picture of the call)."""
    now = [100.0]

    async def scenario():
        socket = Socket()
        line = Line()
        session = await connected(socket, line=line)

        async def failing(_raw):
            now[0] += 0.3
            raise RuntimeError("the write failed")

        socket.during_send = failing
        with pytest.raises(RuntimeError, match="the write failed"):
            await session.write_picture(PICTURE)
        assert not session._send_lock.locked()
        socket.during_send = None
        await asyncio.wait_for(session.write(AUDIO), 1)
        assert socket.log == ["ping", "ping", PICTURE, "ping", AUDIO], "the failed fence still wrote its second ping, then speech"
        socket.pongs[-2].set_result(0.1)
        socket.pongs[-1].set_result(0.1)
        await settle()
        assert line.calls == [("launched",), ("lost",)] and line.flying == 0
        assert line.allowance == float("inf") and not line.paused
    run(scenario, now)


def test_a_picture_cancelled_while_waiting_for_the_send_lock_launches_and_reports_nothing():
    """The review's blocker: a writer cancelled before it held the lock had been counted in flight forever,
    and every later picture of the call waited behind a fence that would never report."""
    async def scenario():
        socket = Socket()
        line = Line()
        session = await connected(socket, line=line)
        await session._send_lock.acquire()
        waiting = asyncio.create_task(session.write_picture(PICTURE))
        await settle()
        waiting.cancel()
        await settle()
        session._send_lock.release()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        assert line.flying == 0 and line.calls == [] and socket.log == ["ping"]
        await asyncio.wait_for(session.write_picture(PICTURE), 1)
        assert line.calls == [("launched",)] and socket.log == ["ping", "ping", PICTURE, "ping"]
    run(scenario)


def test_a_snapshot_that_raises_launches_nothing_and_frees_the_lock():
    async def scenario():
        socket = Socket()
        line = Line()
        session = await connected(socket, line=line)

        def broken():
            raise RuntimeError("no snapshot")

        with pytest.raises(RuntimeError, match="no snapshot"):
            await session.write_picture(PICTURE, snapshot=broken)
        assert line.calls == [] and line.flying == 0 and socket.log == ["ping"]
        assert not session._send_lock.locked()
    run(scenario)


# -- 7. what the line hears ----------------------------------------------------------------------------
def test_a_picture_is_launched_before_its_write_and_sampled_on_its_report():
    now = [100.0]

    async def scenario():
        log = []
        socket = Socket(log=log)
        line = Line(log=log)
        session = await connected(socket, line=line)
        await session.write_picture(PICTURE)
        assert log == ["ping", ("launched",), "ping", PICTURE, "ping"]
        socket.pongs[-2].set_result(0.1)
        socket.pongs[-1].set_result(0.2)
        await settle()
        assert log[-1][0] == "sampled" and log[-1][1] == len(frame_of(PICTURE)) and line.flying == 0
    run(scenario, now)


def test_an_opening_is_reported_as_opened_and_never_launched():
    now = [100.0]

    async def scenario():
        socket = Socket()
        line = Line()
        session = await connected(socket, line=line)
        await session.write_opening(PICTURE)
        assert socket.log == ["ping", "ping", PICTURE, "ping"] and line.calls == []
        socket.pongs[-2].set_result(0.1)
        socket.pongs[-1].set_result(0.2)
        await settle()
        (call,) = line.calls
        assert call[0] == "opened" and call[1] == len(frame_of(PICTURE))
        assert call[2] == pytest.approx(0.1) and call[3] == pytest.approx(0.1)
        assert line.flying == 0
    run(scenario, now)


def test_heard_tells_the_line_the_last_writes_wire_bytes_and_its_seconds():
    async def scenario():
        socket = Socket()
        line = Line()
        session = await connected(socket, line=line)
        await session.write(AUDIO)
        session.heard(0.25)
        assert line.calls == [("heard", len(frame_of(AUDIO)), 0.25)]
    run(scenario)


def test_without_a_line_pictures_and_openings_are_plain_writes_and_heard_is_nothing():
    async def scenario():
        socket = Socket()
        session = await connected(socket, line=None)
        assert not session.fences
        await session.write_picture(PICTURE)
        await session.write_opening(AUDIO)
        session.heard(0.25)
        assert socket.log == [PICTURE, AUDIO], "a session nobody gave a line puts nothing extra on its socket"
    run(scenario)


# -- 8. compression -------------------------------------------------------------------------------------
@pytest.mark.parametrize("extensions, compresses", [(["permessage-deflate"], True), ([], False)])
def test_compresses_follows_the_negotiated_extensions(extensions, compresses):
    async def scenario():
        session = await connected(Socket(extensions=extensions), line=Line())
        assert session.compresses is compresses
    run(scenario)


# -- 9. a write the host reads its marked rows for ------------------------------------------------------
MARKED = {"role": "user", "content": "A fictional neighbour said the kettle is blue.", HOST_TEXT_SHA_KEY: "0" * 64}
PLAIN = {"role": "user", "content": "A fictional owner asks about the kettle."}


def test_the_hosts_read_of_a_marked_row_runs_after_every_wait_for_the_send_lock():
    async def scenario():
        socket = Socket()
        session = await connected(socket)
        order = []

        async def check(rows):
            order.append("read")
            return rows

        session._before_context_write = check
        await session._send_lock.acquire()  # another write holds the socket
        writing = asyncio.create_task(session.write_rows((MARKED,), lambda kept: AUDIO if kept else None))
        await settle()
        assert order == [] and socket.log == [], "nothing is read while the write still waits for the socket"
        order.append("free")
        session._send_lock.release()
        assert await asyncio.wait_for(writing, 1) == (MARKED,)
        assert order == ["free", "read"] and socket.log == [AUDIO]
    run(scenario)


def test_a_fenced_write_reads_the_host_after_its_first_ping_and_the_read_is_not_the_lines_hold():
    now = [100.0]

    async def scenario():
        log = []
        socket = Socket(log=log)
        session = await connected(socket, line=Line(log=log))

        async def check(rows):
            log.append("read")
            now[0] += 5.0  # the host's read took five seconds inside the fence
            return rows

        async def slow(_raw):
            now[0] += 0.3

        session._before_context_write, socket.during_send = check, slow
        assert await session.write_rows((MARKED,), lambda kept: PICTURE if kept else None, picture=True) == (MARKED,)
        assert log == ["ping", ("launched",), "ping", "read", PICTURE, "ping"], "no ping between the read and the message"
        socket.pongs[-2].set_result(0.15)
        socket.pongs[-1].set_result(0.25)
        await settle()
        name, wire, hold, trip = log[-1]
        assert name == "sampled" and wire == len(frame_of(PICTURE)) == session.wrote
        assert hold == pytest.approx(0.4)  # (105.3 + 0.25) - (100.0 + 0.15) - 5.0
        assert trip == pytest.approx(0.15)
    run(scenario, now)


def test_rows_the_host_withdraws_at_the_write_are_not_written_and_a_fenced_write_of_none_is_lost():
    async def scenario():
        socket, line = Socket(), Line()
        session = await connected(socket, line=line)
        built = []

        async def check(rows):
            return tuple(row for row in rows if row is not MARKED)

        def build(kept):
            built.append(kept)
            return {"rows": [row["content"] for row in kept]} if kept else None

        session._before_context_write = check
        assert await session.write_rows((MARKED, PLAIN), build) == (PLAIN,)
        assert socket.log == ["ping", {"rows": [PLAIN["content"]]}], "the write carries what the read left"
        assert await session.write_rows((MARKED,), build, picture=True) == ()
        assert built == [(PLAIN,), ()] and socket.log[2:] == ["ping", "ping"], "a fence with no message between its pings"
        assert not session._send_lock.locked()
        socket.pongs[-2].set_result(0.1)
        socket.pongs[-1].set_result(0.1)
        await settle()
        assert line.calls == [("launched",), ("lost",)] and line.flying == 0, "no measurement, and nothing left in flight"
        assert line.allowance == float("inf") and not line.paused
    run(scenario)


def test_rows_the_host_still_allows_wait_once_the_adapters_own_condition_ended_during_the_read():
    async def scenario():
        socket = Socket()
        session = await connected(socket)
        answer, allowed, built = [], [True], []

        async def check(rows):
            answer.append("began")  # an answer begins while the host reads
            return rows if allowed[0] else ()

        def build(kept):
            built.append(kept)
            return AUDIO if kept else None

        session._before_context_write = check
        assert await session.write_rows((MARKED,), build, still=lambda: not answer) is None
        assert socket.log == [] and built == [], "nothing is built or written: the row waits where the adapter keeps it"
        allowed[0] = False
        assert await session.write_rows((MARKED,), build, still=lambda: not answer) == ()
        assert socket.log == [] and built == [()], "a row the host took back does not wait"
        assert not session._send_lock.locked()
    run(scenario)


def test_a_write_with_no_marked_row_and_a_session_no_host_bound_ask_nothing():
    async def scenario():
        socket = Socket()
        session = await connected(socket)
        asked = []

        async def check(rows):
            asked.append(rows)
            return rows

        def never():
            asked.append("still")
            return False

        session._before_context_write = check
        assert await session.write_rows((PLAIN,), lambda kept: AUDIO, still=never) == (PLAIN,)
        session._before_context_write = None
        assert await session.write_rows((MARKED,), lambda kept: PICTURE, still=never) == (MARKED,)
        assert asked == [] and socket.log == [AUDIO, PICTURE], "each is today's write of what it was handed"
    run(scenario)


def test_an_opening_write_the_host_finds_stale_is_not_written_claims_nothing_and_reports_no_opening():
    async def scenario():
        socket, line = Socket(), Line()
        session = await connected(socket, line=line)
        claimed, asked = [], []

        async def stale():
            asked.append(True)
            raise RealtimeSetupError("prepared_stale", "a sealed source row is no longer heard")

        session._before_opening_write, session._opening_unproved = stale, frozenset({1})
        await session.write_opening_rows(AUDIO, (0,), ready=lambda: claimed.append("unguarded"))
        assert asked == [] and claimed == ["unguarded"] and socket.log == ["ping", AUDIO], "its rows are not guarded"
        with pytest.raises(RealtimeSetupError) as refused:
            await session.write_opening_rows(PICTURE, (1,), measured=True, ready=lambda: claimed.append("guarded"))
        assert refused.value.code == "prepared_stale" and asked == [True] and claimed == ["unguarded"]
        assert socket.log == ["ping", AUDIO, "ping", "ping"], "the measured opening's fence closed around no message"
        assert not session._send_lock.locked()
        with pytest.raises(RealtimeSetupError):  # None: a setup that restates every selected row
            await session.write_opening_rows(PICTURE, ready=lambda: claimed.append("whole"))
        assert socket.log == ["ping", AUDIO, "ping", "ping"] and claimed == ["unguarded"]
        socket.pongs[-2].set_result(0.1)
        socket.pongs[-1].set_result(0.1)
        await settle()
        assert line.calls == [], "nothing opened"
    run(scenario)


@pytest.mark.parametrize("read", ["a-marked-row-the-host-reads", "no-row-the-host-reads"])
def test_a_measured_row_write_the_socket_took_is_recorded_though_its_second_ping_failed(read):
    """The record of a write is the socket taking its message. A measured write pings once more after that: when
    that ping cannot be written the caller still gets its error and the line is told the measurement is lost, and
    the rows that went are recorded all the same, once."""
    async def scenario():
        socket, line = Socket(), Line()
        sink = socket.transport  # where the socket's bytes land, under the session's counter
        session = await connected(socket, line=line)
        recorded, rows = [], (MARKED, PLAIN)

        async def closed():
            raise ConnectionError("the socket closed")

        async def then_closed(_raw):
            socket.ping = closed

        async def check(kept):
            return kept

        session._before_context_write = check if read == "a-marked-row-the-host-reads" else None
        socket.during_send = then_closed
        with pytest.raises(ConnectionError, match="the socket closed"):
            await session.write_rows(rows, lambda kept: PICTURE if kept else None, picture=True, sent=recorded.append)
        assert socket.log[-1] == PICTURE and sink.chunks[-1] == frame_of(PICTURE), "the message went whole"
        assert recorded == [rows], "recorded where the socket took it, before the ping that failed"
        socket.pongs[-1].set_result(0.1)
        await settle()
        assert line.calls == [("launched",), ("lost",)] and not session._send_lock.locked()
    run(scenario)


@pytest.mark.parametrize("measured", [True, False])
def test_a_row_write_the_socket_refused_records_nothing(measured):
    """A socket write that fails carried nothing: its error reaches the caller and no row is recorded, whether or
    not the pings around a measured write still went."""
    async def scenario():
        socket = Socket()
        session = await connected(socket, line=Line() if measured else None)
        recorded = []

        async def refused(_raw):
            raise ConnectionError("the socket closed")

        async def check(kept):
            return kept

        session._before_context_write, socket.during_send = check, refused
        for rows in ((MARKED, PLAIN), (PLAIN,)):  # one the host reads, one it does not
            with pytest.raises(ConnectionError):
                await session.write_rows(rows, lambda kept: PICTURE if kept else None, picture=measured,
                                         sent=recorded.append)
        assert recorded == [] and session.fences is measured and not session._send_lock.locked()
    run(scenario)


def test_a_row_write_records_the_rows_that_went_once_and_nothing_where_nothing_went():
    async def scenario():
        socket = Socket()
        session = await connected(socket)
        recorded, withdrawn = [], []

        def build(kept):
            return AUDIO if kept else None

        async def check(rows):
            return tuple(row for row in rows if row not in withdrawn)

        assert await session.write_rows((PLAIN,), build, sent=recorded.append) == (PLAIN,)  # no check is bound
        session._before_context_write = check
        assert await session.write_rows((MARKED, PLAIN), build, still=lambda: False, sent=recorded.append) is None
        withdrawn.append(MARKED)
        assert await session.write_rows((MARKED, PLAIN), build, sent=recorded.append) == (PLAIN,)
        assert await session.write_rows((MARKED,), build, sent=recorded.append) == ()
        assert recorded == [(PLAIN,), (PLAIN,)] and socket.log == [AUDIO, AUDIO]
    run(scenario)
