"""Recovered peer codec and Presence attribution using disposable synthetic data."""
from __future__ import annotations

import asyncio
import json
import struct
import time

import pytest

from ouroboros import call_protocol as cp
from ouroboros.call_peers import LiveCallHub
from ouroboros.gateway.call_ws import INPUT_RETRY_SECONDS, SOCKET_POLL_SECONDS, serve_peer

PEER_CONTROL_BYTES = 16 * 1024  # published as call_socket.max_control_bytes
# Fewer characters than a peer's control may carry bytes, and far more UTF-8 bytes than that.
LONG_WORDS = "Синтетическая длинная реплика звонка 🐍. " * 400


def hello(role=cp.PEER_OWNER):
    return json.dumps({"type": "hello", "protocol": 1, "role": role, "mic": True, "speaker": True, "rate": 24000})


class PeerSocket:
    """The far side of the real socket door: one scripted peer and everything it is sent."""

    def __init__(self, *texts):
        self.incoming = asyncio.Queue()
        self.sent, self.frames, self.closed = [], [], []
        for text in texts:
            self.incoming.put_nowait({"type": "websocket.receive", "text": text})

    async def accept(self):
        pass

    async def receive(self):
        return await self.incoming.get()

    async def send_text(self, text):
        self.sent.append(json.loads(text))

    async def send_bytes(self, data):
        self.frames.append(data)

    async def close(self, **reason):
        self.closed.append(reason)
        self.incoming.put_nowait({"type": "websocket.disconnect"})


async def _joined(hub):
    while not hub.peers():
        await asyncio.sleep(.001)


@pytest.mark.parametrize("role,skill", [(cp.PEER_OWNER, ""), (cp.PEER_MEETING, "synthetic-transport")],
                         ids=["owner_surface", "companion"])
def test_long_queued_captions_survive_flush_and_close_and_reach_the_peer_whole(role, skill):
    assert len(LONG_WORDS) < PEER_CONTROL_BYTES < len(LONG_WORDS.encode("utf-8"))
    monologue = LONG_WORDS * 64  # no second, larger limit waits behind the first

    async def scenario():
        hub = LiveCallHub(cp.CallSpec("synthetic-long-caption", 1, "synthetic", "synthetic"))
        socket = PeerSocket(hello(role))
        door = asyncio.create_task(serve_peer(socket, hub, role=role, skill=skill))
        await asyncio.wait_for(_joined(hub), 5)
        # Nothing here awaits, so the door cannot drain: flush and close meet these still queued.
        hub.play(b"\x01\x00" * 480, "answer")
        hub.send_caption("ouroboros", LONG_WORDS, False, "answer")
        hub.send_caption("owner", monologue, True, "words")
        barge_in = hub.flush()
        hub.send_caption("ouroboros", LONG_WORDS + "!", True, "answer", replace=True)
        hub.close("finished")
        await asyncio.wait_for(door, 5)
        assert not socket.frames, "a flush retires queued audio of the older epoch"
        assert hub.epoch == barge_in + 1, "closing flushes again, over the same queue"
        last_flush = max(i for i, m in enumerate(socket.sent) if m["type"] == "flush")
        assert socket.sent[last_flush]["epoch"] == hub.epoch
        captions = [(m["speaker"], m["text"], m["final"], m["item_id"], m["replace"]) for m in socket.sent[last_flush + 1:]
                    if m["type"] == "caption"]
        # hub.play names its item with one empty, non-final binding caption before any words of that item
        assert captions[0] == ("ouroboros", "", False, "answer", False)
        assert captions[1:] == [("ouroboros", LONG_WORDS, False, "answer", False), ("owner", monologue, True, "words", False),
                                ("ouroboros", LONG_WORDS + "!", True, "answer", True)]
        assert socket.sent[-1]["type"] == "state" and socket.sent[-1]["state"] == cp.STATE_CLOSED
        assert socket.closed[0] == {"code": 1000, "reason": "call_closed"}
    asyncio.run(scenario())


@pytest.mark.parametrize("timing", ["before_hello", "after_empty_read"])
def test_ended_call_names_its_close_even_when_the_peer_misses_the_final_state(monkeypatch, timing):
    async def scenario():
        hub = LiveCallHub(cp.CallSpec("synthetic-ended", 1, "synthetic", "synthetic"))
        if timing == "before_hello":
            socket = PeerSocket()
            hub.close("finished")
        else:
            socket = PeerSocket(hello())
            read = hub.next_outgoing

            def close_after_empty_read(peer_id):
                message = read(peer_id)
                if message is None:
                    hub.close("finished")
                return message

            monkeypatch.setattr(hub, "next_outgoing", close_after_empty_read)
        await asyncio.wait_for(serve_peer(socket, hub, role=cp.PEER_OWNER), 5)
        # A peer still before hello is not sent the call's state; one already attached is sent it first.
        final = [m for m in socket.sent if m.get("state") == cp.STATE_CLOSED]
        assert bool(final) is (timing == "after_empty_read") and socket.sent[-len(final):] == final
        assert socket.closed[0] == {"code": 1000, "reason": "call_closed"}

    asyncio.run(scenario())


@pytest.mark.parametrize("notice", [None, {"code": "input_refused", "template": "The call could not start on {engine}.",
                                           "values": {"engine": "Synthetic engine"}}], ids=["plain", "typed"])
def test_a_closed_state_carries_a_refusals_typed_words_only_when_given(notice):
    async def scenario():
        hub = LiveCallHub(cp.CallSpec("synthetic-refused", 1, "synthetic", "synthetic"))
        socket = PeerSocket(hello())
        door = asyncio.create_task(serve_peer(socket, hub, role=cp.PEER_OWNER))
        await asyncio.wait_for(_joined(hub), 5)
        hub.close("input_refused", detail="Synthetic refusal.", action="settings", notice=notice)
        await asyncio.wait_for(door, 5)
        final = socket.sent[-1]
        assert final["type"] == "state" and final["state"] == cp.STATE_CLOSED
        assert (final["reason"], final["detail"], final["action"]) == ("input_refused", "Synthetic refusal.", "settings")
        assert final.get("notice") == notice  # absent without one: the message an older page already reads
    asyncio.run(scenario())


def test_send_timeout_keeps_its_close_reason_on_a_live_call():
    class TimedOutPeer(PeerSocket):
        async def send_text(self, text):
            raise asyncio.TimeoutError

    async def scenario():
        hub = LiveCallHub(cp.CallSpec("synthetic-timeout", 1, "synthetic", "synthetic"))
        socket = TimedOutPeer(hello())
        await asyncio.wait_for(serve_peer(socket, hub, role=cp.PEER_OWNER), 5)
        assert socket.closed[0] == {"code": 1008, "reason": "peer_send_timeout"}

    asyncio.run(scenario())


@pytest.mark.parametrize("over", [0, 1], ids=["at_the_bound", "one_byte_over"])
def test_a_peers_control_stays_bounded_in_utf8_bytes_at_the_socket_door(over):
    def control(words):
        return json.dumps({"type": "context", "text": words, "source": "synthetic"}, ensure_ascii=False,
                          separators=(",", ":"))

    room = PEER_CONTROL_BYTES + over - len(control("").encode("utf-8"))
    words = "🐍" * (room // 4) + "x" * (room % 4)
    assert len(words) < PEER_CONTROL_BYTES / 3, "the bound counts bytes, never characters"
    assert len(control(words).encode("utf-8")) == PEER_CONTROL_BYTES + over

    async def scenario():
        hub = LiveCallHub(cp.CallSpec("synthetic-peer-bound", 1, "synthetic", "synthetic"))
        socket = PeerSocket(hello(), control(words))
        door = asyncio.create_task(serve_peer(socket, hub, role="owner"))
        events = []
        while not any(isinstance(event, (cp.PeerControl, cp.PeerLeft)) for event in events):
            event = hub.next_event(0)
            if event is None:
                await asyncio.sleep(.001)
            else:
                events.append(event)
        socket.incoming.put_nowait({"type": "websocket.disconnect"})
        await asyncio.wait_for(door, 5)
        while (event := hub.next_event(0)) is not None:
            events.append(event)
        hub.close("fixture_cleanup")
        return socket, events

    socket, events = asyncio.run(scenario())
    if over:
        assert socket.closed[0] == {"code": 1008, "reason": "invalid_call_control"}
        assert [type(e) for e in events] == [cp.PeerJoined, cp.PeerLeft] and events[1].reason == "invalid_call_control"
    else:
        assert [type(e) for e in events] == [cp.PeerJoined, cp.PeerControl, cp.PeerLeft]
        assert events[1].message["text"] == words


def test_a_quiet_joined_peer_wakes_the_door_only_for_its_messages_and_the_end_of_the_call():
    """Beside the sender's 10 ms poll a receive timeout held Windows' loop (a 15.6 ms monotonic clock) at a full
    core for the whole call (#3796): after hello only the peer's message or the call's end may wake the door."""

    class SilentCloseSocket(PeerSocket):
        """A close that hands no disconnect back to the door: the call's end must reach it through the sender's
        end, not through a transport that happens to answer every close."""

        async def close(self, **reason):
            self.closed.append(reason)

    async def next_control(hub):
        while not isinstance(event := hub.next_event(0), cp.PeerControl):
            await asyncio.sleep(.001)
        return event

    async def scenario():
        loop, timers = asyncio.get_running_loop(), []
        arm = loop.call_at

        def call_at(when, callback, *args, **kwargs):  # every asyncio timer, whichever call arms it
            timers.append(asyncio.current_task())
            return arm(when, callback, *args, **kwargs)

        loop.call_at = call_at
        hub = LiveCallHub(cp.CallSpec("synthetic-quiet-peer", 1, "synthetic", "synthetic"))
        socket = SilentCloseSocket(hello())
        door = asyncio.create_task(serve_peer(socket, hub, role="owner"))
        await asyncio.wait_for(_joined(hub), 5)
        joined = len(timers)  # the door entered its post-hello wait in the step that joined the peer
        await asyncio.sleep(.2)  # twenty receive timeouts before #3796
        quiet = [task for task in timers[joined:] if task is door]
        socket.incoming.put_nowait({"type": "websocket.receive", "text": json.dumps({"type": "mute", "muted": True})})
        control = await asyncio.wait_for(next_control(hub), 5)
        hub.close("finished")
        await asyncio.wait_for(door, 5)
        return quiet, control, socket

    quiet, control, socket = asyncio.run(scenario())
    assert quiet == [], "a quiet joined peer's door armed a timer"
    assert control.message == {"type": "mute", "muted": True}, "the door still reads a joined peer's messages"
    assert socket.sent[-1]["type"] == "state" and socket.sent[-1]["state"] == cp.STATE_CLOSED
    assert socket.closed[0] == {"code": 1000, "reason": "call_closed"}, "the sender's end ends the door"


def test_the_doors_periodic_waits_outlast_one_tick_of_the_loops_clock():
    """Two waits shorter than one clock tick in different tasks keep each other due and never let the loop block: on
    Windows before Python 3.13 (15.6 ms ticks) two quiet peers' 10 ms senders held the server at a full core (#3796)."""
    tick = time.get_clock_info("monotonic").resolution  # what asyncio's loop takes as its clock resolution
    assert SOCKET_POLL_SECONDS > tick and INPUT_RETRY_SECONDS > tick
    if tick < .01:
        assert SOCKET_POLL_SECONDS == .01, "where the clock is fine the sender keeps its 10 ms poll"


def test_bounded_codec_keeps_reading_server_controls(subtests):
    for kind in cp.SERVER_MESSAGE_TYPES:
        with subtests.test(kind=kind):
            message = {"type": kind}
            assert cp.decode_control(cp.encode_control(message)) == message


def test_a_long_server_caption_is_whole_json_beyond_the_bounded_peer_reader():
    caption = {"type": "caption", "speaker": "ouroboros", "text": LONG_WORDS, "final": True, "item_id": "answer",
               "replace": False}
    text = cp.encode_control(caption)
    assert len(text) < PEER_CONTROL_BYTES < len(text.encode("utf-8"))
    assert json.loads(text) == caption
    with pytest.raises(ValueError, match="too large"):
        cp.decode_control(text)  # the peer reader keeps its bound; nothing reads server text through it


def test_a_peer_cannot_send_the_hosts_own_messages():
    forged = json.dumps({"type": "caption", "speaker": "owner", "text": "Forged words.", "final": True, "item_id": "one"})

    async def scenario():
        hub = LiveCallHub(cp.CallSpec("synthetic-forged-caption", 1, "synthetic", "synthetic"))
        socket = PeerSocket(hello(), forged)
        await asyncio.wait_for(serve_peer(socket, hub, role="owner"), 5)
        hub.close("fixture_cleanup")
        return socket
    assert asyncio.run(scenario()).closed[0] == {"code": 1008, "reason": "invalid_call_control"}


@pytest.mark.parametrize("door", ["owner", "companion"])
def test_a_call_open_body_stays_bounded_before_decoding(door, tmp_path, monkeypatch):
    from starlette.applications import Starlette
    from starlette.testclient import TestClient

    from ouroboros.gateway import call_ws, host_call, host_service

    body = json.dumps({"chat_id": 1, "client_message_id": "я" * (PEER_CONTROL_BYTES // 2)}, ensure_ascii=False).encode("utf-8")
    if door == "owner":
        answer = TestClient(Starlette(routes=call_ws.call_routes())).post("/api/call/open", content=body)
        assert (answer.status_code, answer.json()["code"]) == (409, "control_too_large")
    else:
        async def authenticated(*_args):
            return "synthetic_skill", {}
        monkeypatch.setattr(host_call, "_authenticated", authenticated)
        answer = TestClient(host_service.create_host_service_app(tmp_path)).post("/call/open", content=body)
        assert (answer.status_code, answer.json()["code"]) == (413, "control_too_large")


def _loopback(app):
    """Serve ``app`` with uvicorn on a free loopback port, in its own thread."""
    import socket
    import threading
    import time

    import uvicorn

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan="off"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, name="call-door-loopback", daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert thread.is_alive() and time.monotonic() < deadline, "the loopback server did not start"
        time.sleep(.01)
    return server, thread, sock


def test_words_no_text_frame_can_carry_end_the_call_at_their_sender_and_leave_no_phantom_peer():
    """A real socket, door, hub and driver; only the provider and the page are scripted.

    Malformed provider JSON can carry an unpaired surrogate, which no UTF-8 text frame can.
    Refused only inside a peer's socket, it left that dead peer registered, so a paid call
    kept running with nobody listening while later valid words went nowhere."""
    from starlette.applications import Starlette
    from websockets.asyncio.client import connect
    from websockets.exceptions import ConnectionClosed

    from ouroboros.call_peers import close_hub, open_owner_hub
    from ouroboros.gateway import call_ws
    from tests.test_live_conversation_driver import Host, started

    broken = "Synthetic partial answer \ud83d"
    hub, created = open_owner_hub(cp.CallSpec("synthetic-unencodable-caption", 1, "synthetic", "synthetic"))
    assert created
    server, thread, sock = _loopback(Starlette(routes=call_ws.call_routes()))
    received, closed = [], []

    async def until(predicate, facts):
        deadline = asyncio.get_running_loop().time() + 20  # a hang detector, not a latency claim
        while not predicate():
            assert asyncio.get_running_loop().time() < deadline, facts()
            await asyncio.sleep(.01)

    async def scenario():
        host = Host()
        host.hub = hub
        task, session = await started(host)
        try:
            async with connect(f"ws://127.0.0.1:{sock.getsockname()[1]}/ws/call/{hub.call_id}") as page:
                async def read():
                    try:
                        async for text in page:
                            received.append(json.loads(text))
                    except ConnectionClosed:
                        pass
                    closed.append(page.close_code)
                reader = asyncio.create_task(read())
                await page.send(hello())
                session.emit("ready", input_rate=24000, output_rate=24000)
                await until(lambda: any(m.get("state") == cp.STATE_LIVE for m in received), lambda: received)
                # Valid words, more UTF-8 bytes than a peer's control may carry, cross the real socket whole.
                session.emit("caption", speaker="owner", item_id="owner-long", text=LONG_WORDS, final=True)
                await until(lambda: any(m.get("text") == LONG_WORDS for m in received), lambda: closed)
                session.emit("caption", speaker="ouroboros", item_id="answer", text=broken, final=False)
                session.emit("caption", speaker="ouroboros", item_id="answer", text="Synthetic final answer.", final=True)
                await until(lambda: task.done() or closed, lambda: hub.peers())
                assert task.done(), {"call": "still running", "registered_peers": hub.peers(), "page_closed": closed}
                with pytest.raises(UnicodeEncodeError):
                    await task  # the words' sender ends the call, at its first unsendable caption
                close_hub(hub.call_id, "call_failed")  # the turn's own teardown
                await until(lambda: closed, lambda: received[-3:])
                await reader
            await until(lambda: not hub.peers(), lambda: {"registered_peers": hub.peers()})
            return host
        finally:
            close_hub(hub.call_id, "fixture_cleanup")
            await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 20)

    try:
        host = asyncio.run(scenario())
    finally:
        server.should_exit = True
        thread.join(10)
        sock.close()
    assert not thread.is_alive()
    captions = [(m["speaker"], m["text"], m["final"]) for m in received if m["type"] == "caption"]
    assert captions == [("owner", LONG_WORDS, True)], "nothing after the refused caption is shown"
    assert [(row["speaker"], row["text"]) for row in host.captions] == [("owner", LONG_WORDS)]
    assert received[-1]["type"] == "state" and received[-1]["state"] == cp.STATE_CLOSED
    assert received[-1]["reason"] == "call_failed" and closed == [1000]


def test_mixed_audio_and_meeting_bye_keep_nonowner_provenance():
    hub = LiveCallHub(cp.CallSpec("synthetic-mix", 1, "synthetic", "synthetic"), rates=(24000, 24000))
    for name, role in (("owner", cp.PEER_OWNER), ("guest", cp.PEER_MEETING)):
        hub.join(cp.PeerInfo(name, role, True, True), 24000)
        assert isinstance(hub.next_event(0), cp.PeerJoined)
        frame = cp.AudioFrame(cp.FRAME_AUDIO_IN, 0, 1, 24000, 0, struct.pack("<480h", *([1000] * 480)))
        assert hub.receive_audio(name, cp.decode_frame(cp.encode_frame(frame)))
    mixed = hub.next_event(.1)
    assert isinstance(mixed, cp.PeerAudio) and mixed.role == cp.PEER_MEETING
    assert struct.unpack("<480h", mixed.pcm) == (2000,) * 480
    hub.receive_control("guest", {"type": "bye"})
    assert not hub.ended_by_owner
    hub.receive_control("owner", {"type": "bye"})
    assert hub.ended_by_owner
    hub.close("fixture_cleanup")


def test_a_slow_uploads_picture_reaches_every_surface_once_and_a_late_one_on_joining():
    """The page's quiet line about a reduced or paused picture (#2466): news once per change, replayed to a
    surface that joins while it holds, and nothing to replay once the picture is whole again."""
    hub = LiveCallHub(cp.CallSpec("synthetic-video-status", 1, "synthetic", "synthetic"), rates=(24000, 24000))

    def received(peer_id):
        messages = []
        while (text := hub.next_outgoing(peer_id)) is not None:
            messages.append(json.loads(text))
        return [message for message in messages if message["type"] == "video"]

    try:
        hub.join(cp.PeerInfo("owner", cp.PEER_OWNER, True, True), 24000)
        assert received("owner") == [], "a joining surface starts with the whole picture"
        hub.send_video(cp.VIDEO_REDUCED, "screen")
        hub.send_video(cp.VIDEO_REDUCED, "screen")
        assert received("owner") == [{"type": "video", "status": "reduced", "kind": "screen"}]
        hub.send_video(cp.VIDEO_PAUSED, "screen")
        assert received("owner") == [{"type": "video", "status": "paused", "kind": "screen"}]
        hub.join(cp.PeerInfo("late", cp.PEER_OWNER, True, True), 24000)
        assert received("late") == [{"type": "video", "status": "paused", "kind": "screen"}]
        hub.send_video(cp.VIDEO_OK, "screen")
        assert received("owner") == received("late") == [{"type": "video", "status": "ok", "kind": "screen"}]
        hub.join(cp.PeerInfo("later", cp.PEER_OWNER, True, True), 24000)
        assert received("later") == [], "a whole picture is not news to a joining surface"
        with pytest.raises(ValueError):
            hub.send_video("blurred", "screen")
        with pytest.raises(ValueError):
            hub.send_video(cp.VIDEO_PAUSED, "window")
    finally:
        hub.close("fixture_cleanup")


def test_a_surface_that_joins_while_a_tool_runs_is_told_so():
    """The second window of a call shows the running tool as the first one does; one that ended is no news to it."""
    hub = LiveCallHub(cp.CallSpec("synthetic-activity", 1, "synthetic", "synthetic"), rates=(24000, 24000))

    def joined(peer_id):
        hub.join(cp.PeerInfo(peer_id, cp.PEER_OWNER, True, True), 24000)
        messages = [json.loads(text) for text in iter(lambda: hub.next_outgoing(peer_id), None)]
        return [message for message in messages if message["type"] == "activity"]

    try:
        assert joined("owner") == []
        hub.send_activity("working", "Reading a file")
        assert joined("late") == [{"type": "activity", "activity": "working", "label": "Reading a file"}]
        hub.send_activity("idle")
        assert joined("later") == []
    finally:
        hub.close("fixture_cleanup")


def test_the_video_status_is_a_published_server_message():
    from ouroboros.gateway.call_contracts import socket_contract

    message = {"type": "video", "status": cp.VIDEO_PAUSED, "kind": ""}
    assert json.loads(cp.encode_control(message)) == message
    assert socket_contract()["server_messages"]["video"] == "CallVideo"


@pytest.mark.parametrize("claimed_role", ["owner", "meeting"])
def test_shared_socket_parser_refuses_only_peer_role_escalation(claimed_role):
    class Socket:
        def __init__(self):
            self.closed = []
            self.received = False
        async def accept(self):
            pass
        async def receive(self):
            if self.received:
                return {"type": "websocket.disconnect"}
            self.received = True
            return {"type": "websocket.receive", "text": json.dumps({
                "type": "hello", "protocol": 1, "role": claimed_role,
                "mic": True, "speaker": True, "rate": 24000})}
        async def send_text(self, text):
            pass
        async def send_bytes(self, data):
            pass
        async def close(self, **reason):
            self.closed.append(reason)

    hub = LiveCallHub(cp.CallSpec("synthetic-role", 1, "synthetic", "synthetic"))
    socket = Socket()
    asyncio.run(serve_peer(socket, hub, role="meeting", skill="synthetic-transport"))
    if claimed_role == "owner":
        assert socket.closed[0] == {"code": 1008, "reason": "peer_role_forbidden"}
        assert hub.next_event(0) is None
    else:
        assert isinstance(hub.next_event(0), cp.PeerJoined)
        assert isinstance(hub.next_event(0), cp.PeerLeft)
        assert socket.closed == [{"code": 1000, "reason": ""}]  # the door's default close, reason empty
    assert not hub.peers() and not hub.ended_by_owner
    hub.close("fixture_cleanup")


def test_a_sender_that_times_out_while_the_input_queue_stays_full_still_closes_the_peer():
    """The sender can end while this door's microphone frame waits on a full call input. Nothing else woke that
    retry, so an ordinary stalled peer kept its socket past the send deadline until the call itself ended."""
    from ouroboros.call_peers import CallPeerError

    pcm = b"\x01\x00" * 480  # one 20 ms frame at 24 kHz
    frames = [cp.encode_frame(cp.AudioFrame(cp.FRAME_AUDIO_IN, 0, seq, 24000, 0, pcm)) for seq in (0, 1, 2)]

    class StalledSocket(PeerSocket):
        """Its first send waits on the test, then answers as a socket past its send deadline."""

        def __init__(self):
            super().__init__(hello())
            for frame in frames:
                self.incoming.put_nowait({"type": "websocket.receive", "bytes": frame})
            self.stalled = asyncio.Event()

        async def send_text(self, text):
            await self.stalled.wait()
            raise asyncio.TimeoutError

    async def scenario():
        # One queued frame fills the call's input: the next one is retained by the door and refused.
        hub = LiveCallHub(cp.CallSpec("synthetic-stalled-peer", 1, "synthetic", "synthetic"), audio_queue_frames=1)
        read, accepted, refused, leave = hub.receive_audio, [], [], hub.leave

        def counted(peer_id, frame):
            try:
                accepted.append(read(peer_id, frame))  # the hub's own bound, unaltered
            except CallPeerError as exc:
                refused.append(exc.code)
                raise

        def left(peer_id, reason):
            with pytest.raises(CallPeerError, match="input_backpressure"):  # still full when the peer leaves
                hub.receive_audio(peer_id, cp.decode_frame(frames[2]))
            leave(peer_id, reason)

        hub.receive_audio, hub.leave = counted, left
        socket = StalledSocket()
        door = asyncio.create_task(serve_peer(socket, hub, role=cp.PEER_OWNER))
        deadline = asyncio.get_running_loop().time() + 5
        while len(refused) < 2 and asyncio.get_running_loop().time() < deadline:  # held, then retried once
            await asyncio.sleep(.005)
        assert accepted == [True]
        socket.stalled.set()
        await asyncio.wait_for(door, 5)
        assert len(refused) >= 2 and set(refused) == {"input_backpressure"}, "never taken while it waited"
        return socket, hub, len(refused)

    socket, hub, retries = asyncio.run(scenario())
    assert not socket.sent, "the stalled send delivered nothing"
    assert socket.closed == [{"code": 1008, "reason": "peer_send_timeout"}], "closed once, by the sender's end"
    events = [hub.next_event(0), hub.next_event(0)]
    assert isinstance(events[0], cp.PeerJoined) and isinstance(events[1], cp.PeerLeft)
    assert events[1].reason == "disconnected" and not hub.peers()
    hub.close("fixture_cleanup")


def test_presence_utterance_identity_and_mixed_audio_attribution_survive(tmp_path):
    from ouroboros.dialogue_provenance import run_origin
    from ouroboros.presence_call import record_call_utterance
    from ouroboros.presence_runner import presence_chat_id
    from tests._dialogue import chat_rows

    key = "synthetic:account:room:thread"
    task = {"id": "synthetic-presence-call", "chat_id": presence_chat_id(key), "metadata": {"presence": {
        "binding_id": "synthetic-binding", "transport_skill": "synthetic-transport", "behavior_skill": "synthetic-behavior",
        "event": {"source_event_id": "meeting:join", "provider": "synthetic", "account_id": "account",
                  "conversation_id": "room", "thread_id": "thread", "conversation_key": key,
                  "actor": {"platform_actor_id": "meeting", "display_name": "Synthetic meeting"},
                  "conversation": {}, "message": {}}}}}
    for _ in range(2):
        assert record_call_utterance(tmp_path, task, direction="in", text="Participant words.",
                                     utterance_id="one")
    assert record_call_utterance(tmp_path, task, direction="out", text="Generated reply.", utterance_id="two")
    rows = chat_rows(tmp_path)
    assert len(rows) == 2
    assert rows[0]["client_message_id"] == "meeting:join:heard:one"
    assert "identity" not in rows[0]["transport"]  # a call task without a focus has no admitted identity to carry
    for direction, name in (("in", "long-heard"), ("out", "long-spoken")):
        assert record_call_utterance(tmp_path, task, direction=direction, text=LONG_WORDS.strip(), utterance_id=name)
        assert chat_rows(tmp_path)[-1]["text"] == LONG_WORDS.strip()
    assert rows[1]["client_message_id"] == "meeting:join:spoken:two"
    assert rows[0]["sender_label"] == "meeting audio"
    assert rows[0]["transport"]["actor"]["display_name"] == "meeting audio"
    assert {row["presence_provenance"]["binding_id"] for row in rows} == {"synthetic-binding"}
    assert {row["chat_id"] for row in rows} == {task["chat_id"]}
    assert run_origin(task)["owner_ingress"] is False


def test_call_event_uses_ordinary_presence_binding_and_history_identity():
    from types import SimpleNamespace
    from ouroboros.presence_runner import PresenceTurnError, presence_chat_id, presence_turn_event, _stable_numeric_id
    from ouroboros.presence_bindings import conversation_key

    admission = SimpleNamespace(origin=SimpleNamespace(
        transport="synthetic", account_id="account", conversation_id="room", thread_id="thread"))
    payload = dict(source_event_id="event", provider="synthetic", account_id="account",
        conversation_id="room", thread_id="thread", conversation_key="owner-forged-room",
        actor={"platform_actor_id": "participant"}, conversation={}, message={}, text="Participant words")
    event = presence_turn_event(payload, admission)
    assert event.conversation_key == conversation_key("synthetic", "account", "room", "thread")
    assert presence_chat_id(event.conversation_key) == _stable_numeric_id("presence-conversation", event.conversation_key)
    for field in ("provider", "account_id", "conversation_id", "thread_id"):
        with pytest.raises(PresenceTurnError, match="presence_origin_mismatch"):
            presence_turn_event({**payload, field: "forged"}, admission)
    with pytest.raises(PresenceTurnError, match="presence_identity_missing"):
        presence_turn_event({**payload, "actor": {}}, admission)


@pytest.mark.parametrize("direction", ["in", "out"])
def test_call_utterance_waits_for_dialogue_writer_and_keeps_attribution(tmp_path, direction):
    """The #2082 required wait covers both heard and spoken meeting captions."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from ouroboros import dialogue_store
    from ouroboros.chat_references import reference_from_row
    from ouroboros.presence_call import record_call_utterance
    from ouroboros.presence_runner import presence_chat_id
    from tests._dialogue import chat_rows

    key = "synthetic:account:room:thread"
    task = {"id": "synthetic-call", "chat_id": presence_chat_id(key), "metadata": {"presence": {
        "binding_id": "binding", "transport_skill": "transport", "behavior_skill": "behavior",
        "event": {"source_event_id": "join", "provider": "synthetic", "account_id": "account",
                  "conversation_id": "room", "thread_id": "thread", "conversation_key": key,
                  "actor": {"display_name": "Meeting"}, "conversation": {}, "message": {}}}}}
    task["metadata"]["execution_transport"] = {"kind": "live_conversation"}
    dialogue_store.append(tmp_path, "progress", {"text": "warm"})
    holding, release, writing = threading.Event(), threading.Event(), threading.Event()

    def hold():
        with dialogue_store.transaction(tmp_path, write=True):
            holding.set()
            assert release.wait(5)

    def record():
        writing.set()
        return record_call_utterance(tmp_path, task, direction=direction, text="Caption under contention.", utterance_id="one")

    with ThreadPoolExecutor(max_workers=2) as pool:
        holder = pool.submit(hold)
        assert holding.wait(5)
        try:
            saved = pool.submit(record)
            assert writing.wait(5)
            # A non-waiting append would already have refused this held writer.
            assert not threading.Event().wait(.15) and not saved.done()
        finally:
            release.set()
        holder.result(5)
        assert saved.result(5)
    # Inbound replay rejoins the same accepted utterance.
    if direction == "in":
        assert record()
    [row] = chat_rows(tmp_path)
    assert row["text"] == "Caption under contention." and row["direction"] == direction
    assert row["transport"]["actor"]["display_name"] == ("meeting audio" if direction == "in" else "Meeting")
    if direction == "in":
        assert row["sender_label"] == "meeting audio"
    else:
        # #2236 keeps the conversation's actor as provenance, not the reply's author.
        assert not row.get("sender_label") and not row.get("sender_session_id")
    assert reference_from_row(row)["author_label"] == ("meeting audio" if direction == "in" else "Ouroboros")
    assert row["client_message_id"] == f"join:{'heard' if direction == 'in' else 'spoken'}:one"
    assert row["chat_id"] == task["chat_id"] and row["task_id"] == task["id"]


@pytest.mark.parametrize("direction", ["in", "out"])
@pytest.mark.parametrize("live", [False, True])
def test_presence_caption_requires_storage_for_calls_but_keeps_text_reply_best_effort(tmp_path, monkeypatch,
                                                                                    direction, live):
    from ouroboros import dialogue_store
    from ouroboros.presence_call import record_call_utterance

    task = {"id": "synthetic-call", "chat_id": 12, "metadata": {"presence": {
        "binding_id": "binding", "event": {"source_event_id": "join", "provider": "synthetic",
        "account_id": "account", "conversation_id": "room", "thread_id": "", "conversation_key": "room"}}}}
    if live:
        task["metadata"]["execution_transport"] = {"kind": "live_conversation"}
    quiet = []
    def unavailable(*args, **kwargs):
        raise OSError("synthetic unavailable store")
    monkeypatch.setattr(dialogue_store, "append", unavailable)
    monkeypatch.setattr(dialogue_store, "append_quietly", lambda *args: quiet.append(args))
    best_effort = direction == "out" and not live
    name = record_call_utterance(tmp_path, task, direction=direction, text="Caption", utterance_id="one")
    assert name == ("join:spoken:one" if best_effort else "")  # the retained row's name, or "" for none
    assert bool(quiet) is best_effort


def test_offered_samples_count_only_an_items_whole_audio_the_page_credits_to_it():
    """A page's exact playback proof is checked against what the hub sent that connection for the item: from the item's
    first chunk (no late join, no record a long call evicted and the item then resumed), with no flush between chunks
    and with the page binding that item. A first whole 1,000 ms item at 24 -> 48 kHz is 47,999 samples."""
    from ouroboros.call_peers import OFFERED_ITEMS
    from ouroboros.gateway.call_ws import CallPeerError, _control
    hub = LiveCallHub(cp.CallSpec("offered", 1, "test", "test"), rates=(24000, 24000))
    page = lambda peer_id: hub.join(cp.PeerInfo(peer_id, cp.PEER_OWNER, True, True), 48000)
    bind = lambda item: hub.send_caption("ouroboros", "", False, item)
    half = b"\0" * 24000  # 500 ms at 24 kHz
    page("page")
    bind("one")
    hub.play(half, "one")
    page("late")
    hub.play(half, "one")
    assert hub.offered_samples("page", "one", 24000) == 47999
    assert hub.offered_samples("page", "one", 12000) is None  # not all the item's audio
    assert hub.offered_samples("late", "one", 24000) is None  # joined after its first chunk
    bind("two")
    hub.play(half, "two")
    hub.flush()
    hub.play(half, "two")  # its late tail, named again by the hub alone
    assert hub.offered_samples("page", "two", 24000) is None  # a flush fell between its chunks
    for index in range(OFFERED_ITEMS + 1):
        bind(f"other-{index}")
        hub.play(half, f"other-{index}")
    bind("one")
    hub.play(half, "one")  # its record was evicted: only the resumed suffix is counted
    assert hub.offered_samples("page", "one", 36000) is None
    assert _control(json.dumps({"type": "played", "item_id": "one", "played_ms": 999, "played_samples": 47999})) == {
        "type": "played", "item_id": "one", "played_ms": 999, "played_samples": 47999}
    with pytest.raises(CallPeerError):
        _control(json.dumps({"type": "played", "item_id": "one", "played_ms": 999, "played_samples": -1}))
    hub.close("finished")


def test_an_answers_tail_after_the_next_answers_partial_words_stays_credited_to_its_own_item():
    """The engine streams the next answer's first words before the last audio of the answer still playing. The page
    credits audio to the item its latest partial caption named (call.js), so the hub names the playing item again before
    that tail: each of two equally long answers is credited only its own samples, and both stay provable whole."""
    hub = LiveCallHub(cp.CallSpec("reordered", 1, "test", "test"), rates=(24000, 24000))
    hub.join(cp.PeerInfo("page", cp.PEER_OWNER, True, True), 48000)
    half = b"\0" * 24000  # 500 ms at 24 kHz
    hub.send_caption("ouroboros", "", False, "first")  # the driver names an item at its first audio
    hub.play(half, "first")
    hub.send_caption("ouroboros", "Next", False, "second")  # the next answer's words, ahead of the first's tail
    hub.play(half, "first")
    hub.send_caption("ouroboros", "", False, "second")
    hub.play(half + half, "second")
    credited, page = {}, {"bound": ""}

    def read():  # in order, as the page does: a flush forgets the stream's item, audio without one is an error
        while (message := hub.next_outgoing("page")) is not None:
            if isinstance(message, bytes):
                assert page["bound"], "Playback arrived without its speech item."
                credited[page["bound"]] = credited.get(page["bound"], 0) + len(cp.decode_frame(message).pcm) // 2
            elif (control := json.loads(message))["type"] == "flush":
                page["bound"] = ""
            elif control["type"] == "caption" and control["speaker"] == "ouroboros" and control["item_id"] \
                    and not control["final"]:
                page["bound"] = control["item_id"]
    read()
    assert credited == {"first": 47999, "second": 48000}
    assert hub.offered_samples("page", "first", 24000) == credited["first"]
    assert hub.offered_samples("page", "second", 24000) == credited["second"]
    hub.flush()  # barge-in or a rate change; the engine still sends a late tail of the same item, with no caption
    hub.play(half, "second")
    hub.send_caption("ouroboros", "", False, "third")
    hub.play(half + half, "third")
    read()
    assert credited["second"] == 48000 + 23999  # the tail is credited to its own item, never to none
    assert hub.offered_samples("page", "second", 36000) is None  # a flush fell between its chunks: never whole
    assert credited["third"] == 48000 and hub.offered_samples("page", "third", 24000) == 48000  # a new answer proves
    hub.close("finished")
