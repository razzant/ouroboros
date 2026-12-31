"""A Gemini start the server accepts and then refuses ends as a refusal, not as a lost connection.

Recorded 27.11.2026 (spoken probe m08, a setup above the model's input limit): setupComplete, a resumption handle,
the owner's first audio, then the server closed the socket with 1007 "Request contains an invalid argument." at
the first generation, with no error event and no usage. A 1007 before setupComplete or after a generation began keeps
its earlier meaning. 1007 is Google's generic invalid-argument code: nothing here is a window measurement.
"""
from __future__ import annotations

import asyncio
import json

import pytest
from websockets.exceptions import ConnectionClosedError
from websockets.frames import Close

from ouroboros.contracts.live_conversation import Audio
from ouroboros.contracts.realtime import RealtimeSetupError
from tests._live_world import host_world as host_world
from tests.test_gemini_live_boundaries import deny_network  # noqa: F401
from tests.test_gemini_live_boundaries import audio_content, gemini as gemini_fixture, make_session, receive

gemini = gemini_fixture
REFUSED = "Request contains an invalid argument."


def refused():
    return ConnectionClosedError(Close(1007, REFUSED), None)


@pytest.mark.parametrize("model", ["gemini-3.8-live", "gemini-3.8-live-extended-thinking"])
def test_a_close_1007_after_setup_and_before_any_generation_is_the_engines_refusal(gemini, model):
    async def run():
        session, wire = make_session(gemini, model=model)
        observed = []
        session.observe = lambda direction, raw: observed.append((direction, raw))
        try:
            await session.open()
            await session.receive()
            await receive(session, wire, {"sessionResumptionUpdate": {"newHandle": "m08", "resumable": True}})
            await session.send(Audio(b"\x00\x00" * 160, 16000))  # the owner's first words were streamed
            with pytest.raises(RealtimeSetupError) as raised:
                await receive(session, wire, refused())
            assert raised.value.code == "input_refused"
            assert "1007 " + REFUSED in str(raised.value)  # the exact code and reason, for Details
            assert not session.resume_requested  # nothing to resume: no retry
            assert not [raw for direction, raw in observed  # no usage sample, no provider-window fact
                        if direction == 'usage' or 'call.provider_window' in raw]
        finally:
            await session.close()
    asyncio.run(run())


def test_a_close_1007_after_a_generation_began_keeps_its_meaning(gemini):
    async def run():
        session, wire = make_session(gemini)
        try:
            await session.open()
            await session.receive()
            await receive(session, wire, audio_content("Hello", finished=False))
            events = await receive(session, wire, refused())
            closed = next(event.data for event in events if event.kind == "closed")
            assert closed == {"reason": "transport_lost", "resumable": False, "transport_loss": False,
                              "detail": "1007 " + REFUSED}
        finally:
            await session.close()
    asyncio.run(run())


def test_a_close_1007_before_setup_complete_keeps_its_meaning(gemini):
    async def run():
        session, wire = make_session(gemini)
        wire.put(refused())  # read before the setupComplete the fake wire answers to the setup
        try:
            with pytest.raises(ConnectionClosedError):
                await session.open()
        finally:
            await session.close()
    asyncio.run(run())


def test_the_call_ends_on_the_refusal_without_a_reconnection(host_world, gemini):
    from skills.live_conversation.driver import _Call

    async def run():
        session, wire = make_session(gemini)
        try:
            await session.open()
            await session.receive()  # the ready event
            call = _Call(host_world.host)
            call.session = session
            call.connected.set()
            wire.put(refused())
            with pytest.raises(RealtimeSetupError) as raised:
                await asyncio.wait_for(call.provider(), 5)
            assert raised.value.code == "input_refused"
            assert not call.renewing and not call.provider_closed  # ended, not reconnecting
        finally:
            await session.close()
    asyncio.run(run())


@pytest.mark.parametrize("answered", [False, True])
def test_the_refused_input_ends_as_one_calm_notice_with_the_close_behind_details(host_world, monkeypatch, answered):
    from ouroboros import call_peers
    host = host_world.host
    endings = []
    monkeypatch.setattr(call_peers, "get_hub", lambda _: host.hub)
    monkeypatch.setattr(call_peers, "close_hub", lambda *a, **kw: endings.append((a, kw)))

    async def refusing_engine(port):
        if answered:
            port.completed.add("an-earlier-answer")  # the running call's host settled one answer before
        raise RealtimeSetupError("input_refused", "1007 " + REFUSED)
    monkeypatch.setitem(host.turn.feature, "handler", refusing_engine)
    sentence, metadata, trace = host.turn.run(host.ctx, host.messages, host.tools, task=host.task, initial_effort="")
    notice = metadata["host_notice_row"]["notice"]
    assert metadata["reason_code"] == "input_refused" and metadata["execution_status"] == "infra_failed"
    assert sentence.startswith("The call ended on" if answered else "The call could not start on")
    assert "refused its input" in sentence and "1007" not in sentence and REFUSED not in sentence
    assert ("Its transcript is in this room." in sentence) is answered
    assert "1007 Request contains an invalid argument" in notice["details"] and "no window" in notice["details"]
    assert notice["code"] == "input_refused" and notice["step"] == "open_calls"
    assert endings[0][1]["detail"] == metadata["host_notice_row"]["text"] and endings[0][1]["action"] == "settings"
    # The sheet's typed words: the row's own phrase to say in the reader's language, never its step or the raw close.
    sheet = endings[0][1]["notice"]
    assert sheet == {"code": "input_refused", "template": notice["template"], "values": notice["values"]}
    assert "1007" not in json.dumps(sheet) and REFUSED not in json.dumps(sheet)
    assert "fit_refusal" not in trace and "failure" not in metadata
    assert not any(json.loads(json.loads(line)["raw"]).get("type") == "call.fit_refused"
                   for line in host.wire_path.read_text(encoding="utf-8").splitlines())


def test_the_recorded_m08_order_with_the_owners_recognised_words_is_still_the_engines_refusal(gemini):
    """probes/gemini/sessions/m08-live-128k/events.jsonl: setupComplete, a resumption handle, voice activity, the
    owner's recognised words (serverContent.inputTranscription), voice activity, then the 1007 close. The owner's own
    words and voice activity are not a generation, so this is the engine's refusal."""
    async def run():
        session, wire = make_session(gemini)
        try:
            await session.open()
            await session.receive()
            await receive(session, wire, {"sessionResumptionUpdate": {"newHandle": "m08", "resumable": True}})
            await receive(session, wire, {"voiceActivity": {"type": "ACTIVITY_START"}})
            await receive(session, wire, {"serverContent": {"inputTranscription": {"text": "Synthetic owner words."}}})
            await receive(session, wire, {"voiceActivity": {"type": "ACTIVITY_END"}})
            assert not session.generated
            with pytest.raises(RealtimeSetupError) as raised:
                await receive(session, wire, refused())
            assert raised.value.code == "input_refused"
        finally:
            await session.close()
    asyncio.run(run())


def test_a_native_resume_carries_the_generation_so_a_later_1007_keeps_the_partial_receipt(gemini):
    """A response begun on the first socket and carried by a native resume: a 1007 on the resumed socket is not a
    refused start; the carried partial response is settled with its incomplete receipt."""
    from ouroboros.contracts.live_conversation import LiveOptions

    async def run():
        first, wire = make_session(gemini)
        await first.open()
        await first.receive()
        await receive(first, wire, {"sessionResumptionUpdate": {"resumable": True, "newHandle": "resume-1007"}})
        await receive(first, wire, audio_content("I have begun answering", finished=False))
        await receive(first, wire, {"usageMetadata": {"responseTokensDetails": [{"modality": "AUDIO", "tokenCount": 12}]}})
        await receive(first, wire, ConnectionError("synthetic break"))
        assert first.resume_requested
        await first.close()
        second, next_wire = make_session(gemini, LiveOptions(resume_handle="resume-1007"))
        try:
            await second.open()
            await second.receive()
            assert second.generated
            events = await receive(second, next_wire, refused())
            assert any(e.kind == "response_done" and e.data["status"] == "incomplete"
                       and e.data["usage"]["audio_output_tokens"] == 12 for e in events)
            assert any(e.kind == "closed" for e in events)
        finally:
            await second.close()
    asyncio.run(run())


def _buffered_opening(gemini, path, before_close):
    """GWREV7 Astra 3.1 harness: the bundled asyncio WebSocket client (its own frame parser and queue), only the byte
    transport in memory. The engine acknowledges the setup; around the setup image's write it may first deliver an
    explicit error or a usage receipt, then 1007. ``path``: 'opening_image' (the frames are parsed and queued before the
    image write), 'image_in_flight' (they arrive while the handed-over image is still draining). Returns the ending as
    the call sees it and the frames still unread in the client's queue."""
    from unittest.mock import Mock
    from contextlib import asynccontextmanager
    from websockets.asyncio.client import ClientConnection
    from websockets.client import ClientProtocol
    from websockets.datastructures import Headers
    from websockets.exceptions import ConnectionClosed
    from websockets.frames import Frame, Opcode
    from websockets.http11 import Response
    from websockets.protocol import OPEN
    from websockets.uri import parse_uri
    from ouroboros.contracts.live_conversation import LiveOptions
    from tests._live_wire import selected

    async def exercise():
        loop = asyncio.get_running_loop()
        protocol = ClientProtocol(parse_uri("ws://example.invalid/unused"), state=OPEN)
        ws = ClientConnection(protocol, ping_interval=None, close_timeout=1)
        ws.response = Response(101, "Switching Protocols", Headers())
        transport = Mock(spec=asyncio.Transport)
        transport.is_closing.return_value = False
        ws.connection_made(transport)
        sent = []

        def text_frame(body):
            return Frame(Opcode.TEXT, json.dumps(body).encode()).serialize(mask=False)
        marker = ({"error": {"code": 400, "message": "Fixture error on the input image."}} if before_close == "error"
                  else {"usageMetadata": {"promptTokenCount": 71000}} if before_close == "usage" else None)
        terminal = (text_frame(marker) if marker is not None else b"") + Frame(
            Opcode.CLOSE, Close(1007, REFUSED).serialize()).serialize(mask=False)

        def finish(data, reset=False):
            ws.data_received(data)
            ws.connection_lost(ConnectionResetError("end of fixture transport") if reset else None)

        def send_bytes(payload):
            if (payload[0] & 15) != Opcode.TEXT:
                return
            sent.append("setup" if not sent else "image")
            if len(sent) == 1:
                ack = text_frame({"setupComplete": {}})
                if path == "image_in_flight":
                    loop.call_soon(ws.data_received, ack)
                else:
                    loop.call_soon(finish, ack + terminal)
            else:
                ws.pause_writing()
                loop.call_soon(finish, terminal, True)
        transport.write.side_effect = send_bytes

        @asynccontextmanager
        async def connect(model):
            yield ws
        rows = [{"role": "system", "content": "Fixture system."},
                {"role": "user", "content": [{"type": "image_url", "image_url": "data:image/png;base64,AAAA"}]}]
        session = gemini.GeminiSession(selected(messages=rows), LiveOptions(), connect=connect, observe=lambda *_: None)
        try:
            try:
                await session.open()
                ending = "opened"
            except RealtimeSetupError as exc:
                ending = exc.code
            except ConnectionClosed:
                ending = "provider_closed"  # the call's ending for a raw close (live_conversation.run)
            unread = []
            try:
                while True:
                    unread.append(json.loads(await ws.recv()))
            except ConnectionClosed as exc:
                assert exc.rcvd.code == 1007
            return ending, unread, sent
        finally:
            await session.close()
    return asyncio.run(asyncio.wait_for(exercise(), 4))


@pytest.mark.parametrize("path", ["opening_image", "image_in_flight"])
@pytest.mark.parametrize("before_close", ["bare", "error", "usage"])
def test_a_close_met_by_the_setup_image_write_ends_as_on_the_development_branch(gemini, path, before_close):
    """GWREV7 Astra 3.1: the WebSocket client parses and queues frames on its own, so the setup image's write cannot
    know whether an explicit engine error or a usage receipt arrived before the close. No write classifies: the close
    propagates plainly (provider_closed, as on the development branch), and what was queued stays for no one to
    misread; the bare 1007 in these milliseconds is more plausibly the engine's answer to the image itself."""
    ending, unread, sent = _buffered_opening(gemini, path, before_close)
    assert sent == (["setup", "image"] if path == "image_in_flight" else ["setup"]) and ending == "provider_closed", (
        ending, unread, sent)  # queued first: the image write meets the close before reaching the transport
    assert unread == ([] if before_close == "bare" else [json.loads(json.dumps(
        {"error": {"code": 400, "message": "Fixture error on the input image."}} if before_close == "error"
        else {"usageMetadata": {"promptTokenCount": 71000}}))])


@pytest.mark.parametrize("generated", [False, True])
def test_the_reader_still_types_a_1007_it_reads_after_a_setup_image(gemini, generated):
    """A start WITH a setup image whose image write succeeds: a 1007 the reader then reads before any generation is the
    engine's refusal (the m08 order with an image); after a generation it keeps its ordinary meaning."""
    async def run():
        session, wire = make_session(gemini, messages=[{"role": "system", "content": "Host rules."}, {"role": "user",
            "content": [{"type": "image_url", "image_url": "data:image/png;base64,AA=="}]}])
        assert len(session.events) > 1
        try:
            await session.open()
            await session.receive()
            if generated:
                await receive(session, wire, {"serverContent": {"modelTurn": {"parts": [{"text": "Hello."}]}}})
                events = await receive(session, wire, refused())
                assert any(event.kind == "closed" for event in events)
            else:
                with pytest.raises(RealtimeSetupError) as raised:
                    await receive(session, wire, refused())
                assert raised.value.code == "input_refused"
        finally:
            await session.close()
    asyncio.run(run())


@pytest.mark.parametrize("order", ["read_first", "write_first"])
@pytest.mark.parametrize("case", ["receipt", "error", "bare"])
def test_a_prepared_catch_up_write_meets_a_close_as_on_the_development_branch(host_world, gemini, monkeypatch, case,
                                                                            order):
    """GWREV6: the lease's waiting reader is already reading a prepared socket natively, so its catch-up write does not
    know what the socket received. It no longer classifies: for a usage receipt then 1007, an explicit engine error
    then the close, and a bare 1007, in both arrival orders, the close escapes as the plain ConnectionClosed(1007) the
    development branch ends with (shown equal against its adapter; the bare case untyped again is the disclosed
    residual of the work that keeps an incumbent serving when a candidate fails)."""
    from websockets.exceptions import ConnectionClosed
    from ouroboros.contracts.live_conversation import LiveOptions
    from tests._live_wire import Wire
    host = host_world.host
    host._session_opened = True
    host.model = gemini.CATALOG.model("")
    host.turn.native_model = host.model.id
    wire = Wire()
    monkeypatch.setitem(host_world.provider, "session", lambda choice, options, *, observe: gemini.GeminiSession(
        choice, options, connect=wire.connect, observe=observe))
    marker = {"receipt": {"usageMetadata": {"promptTokenCount": 71000}},
              "error": {"error": {"code": 400, "message": "Synthetic explicit provider error"}}, "bare": None}[case]

    async def run():
        lease = await host.prepare_session(LiveOptions())
        session, journaled, loop = lease.session, asyncio.Event(), asyncio.get_running_loop()
        native_observe, native_send = session.observe, wire.send

        def observe(direction, raw):
            native_observe(direction, raw)
            if direction == "receive" and marker is not None and json.loads(raw) == marker:
                journaled.set()

        async def send(raw):
            if "clientContent" in json.loads(raw):
                def deliver():
                    if marker is not None:
                        wire.put(marker)
                    wire.put(refused())
                if order == "read_first":
                    deliver()
                    await (journaled.wait() if marker is not None else asyncio.sleep(0.05))
                else:
                    loop.call_later(0.05, deliver)
                raise refused()
            await native_send(raw)
        session.observe, wire.send = observe, send
        for _ in range(400):
            if session.read_task is not None and not session.read_task.done():
                break
            await asyncio.sleep(0.005)
        assert session.read_task is not None and not session.read_task.done()  # the waiting reader reads natively
        await host.observe_context({"role": "user", "content": "One synthetic catch-up."})

        async def consume(active):
            pytest.fail("a closed catch-up reached the consumer")
        try:
            with pytest.raises((RealtimeSetupError, ConnectionClosed)) as raised:
                await asyncio.wait_for(lease.run(consume), 8)
            assert isinstance(raised.value, ConnectionClosed) and raised.value.rcvd.code == 1007, raised.value
        finally:
            await lease.close()
    asyncio.run(run())


@pytest.mark.parametrize("boundary", ["turnComplete", "generationComplete"])
def test_a_turn_boundary_is_a_generation_even_without_model_output(gemini, boundary):
    """GWREV1 Astra 2.5: an interrupted turn the engine closes with a turn boundary but no model output and no usage
    has generated (the engine took the input and ended a turn); a later 1007 keeps its generic close, as the skill
    says."""
    async def run():
        session, wire = make_session(gemini)
        try:
            await session.open()
            await session.receive()
            await receive(session, wire, {"serverContent": {"inputTranscription": {"text": "Owner speaking."}}})
            await receive(session, wire, {"serverContent": {"interrupted": True}})
            assert not session.generated
            await receive(session, wire, {"serverContent": {boundary: True}})
            assert session.generated and not session.response
            events = await receive(session, wire, refused())
            assert any(e.kind == "closed" for e in events)
        finally:
            await session.close()
    asyncio.run(asyncio.wait_for(run(), 30))


@pytest.mark.parametrize("prior", ["answer", "owner_activity"])
def test_a_serving_reader_settles_what_it_received_before_a_writers_1007_ends_the_call(host_world, gemini, monkeypatch,
                                                                                    prior):
    """GWREV4 Astra 1: on a serving connection Gemini sends an answer with its receipt in one frame, then closes 1007; a
    concurrent microphone write meets the close first. The active reader keeps its right to drain and classify: the
    answered, metered response is settled and the call ends as on the development branch (provider_closed); with only
    the owner's voice activity before the close, it still ends input_refused with nothing settled."""
    from ouroboros import live_usage
    from skills.live_conversation.driver import _Call
    from tests.test_gemini_live_boundaries import make_session
    billed = []
    host = host_world.host
    monkeypatch.setattr(live_usage, "reserve_live_response", lambda **kw: object())
    monkeypatch.setattr(live_usage, "settle_live_response",
                        lambda reservation, **kw: billed.append(kw["raw_usage"]["promptTokenCount"]))
    first = ({"serverContent": {"modelTurn": {"parts": [{"text": "Synthetic answer."}]}, "turnComplete": True},
              "usageMetadata": {"promptTokenCount": 71000, "responseTokenCount": 16,
                                "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 71000}]}}
             if prior == "answer" else {"voiceActivity": {"type": "ACTIVITY_END"}})

    async def run():
        session, wire = make_session(gemini)
        seen = asyncio.Event()
        original_send = wire.send

        def observe(direction, raw):
            host.observe(direction, raw)
            if direction == "receive" and json.loads(raw) == first:
                seen.set()

        async def closed_send(raw):
            if "realtimeInput" in json.loads(raw):
                raise refused()
            await original_send(raw)
        session.observe, wire.send = observe, closed_send
        await session.open()
        call = _Call(host)
        writer = call.writer = asyncio.create_task(call.save_rows())

        async def microphone():
            await call.connected.wait()
            wire.put(first)
            wire.put(refused())
            await seen.wait()  # the reader has the frame before the microphone meets the close
            await session.send(Audio(bytes(320), 16000))
        call.peers = microphone
        try:
            with pytest.raises(RealtimeSetupError) as raised:
                await asyncio.wait_for(call.consume(session), 15)
            result = (raised.value.code, len(host.completed), host._held_input, billed)
            expected = ("provider_closed", 1, 71000, [71000]) if prior == "answer" else ("input_refused", 0, 0, [])
            assert result == expected, result
        finally:
            writer.cancel()
            await asyncio.gather(writer, return_exceptions=True)
            await session.close()
    asyncio.run(run())



@pytest.mark.parametrize("basis,raw", [("cold_estimate", 99_900), ("fresh_route_usage", 99_900), ("cold_estimate", 0)])
def test_a_refusal_on_a_route_with_no_density_says_the_starts_estimated_size(host_world, monkeypatch, basis, raw):
    """GWREV4 Opus R3: the engine's typed refusal gave a person nothing to act on. On a route with no density yet (the
    serving measurement is the cold estimate) the Details add the start's estimated size, why its engine size is
    unknown, that pressing again sends the same and what teaches the route; on a calibrated route they stay as they are."""
    from types import SimpleNamespace
    from ouroboros import call_peers
    host = host_world.host
    monkeypatch.setattr(call_peers, "get_hub", lambda _: host.hub)
    monkeypatch.setattr(call_peers, "close_hub", lambda *a, **kw: None)

    async def refusing_engine(port):
        port._physical_context = SimpleNamespace(measurement_basis=basis)
        port._selected_raw_estimate = raw
        raise RealtimeSetupError("input_refused", "1007 " + REFUSED)
    monkeypatch.setitem(host.turn.feature, "handler", refusing_engine)
    _sentence, metadata, _trace = host.turn.run(host.ctx, host.messages, host.tools, task=host.task, initial_effort="")
    details = metadata["host_notice_row"]["notice"]["details"]
    said = ("An estimate, not what the engine said: the start was 99,900 estimated tokens (characters / 4), and the "
            "host has no comparable measurement of this engine's tokens for a start of this size")
    assert (said in details) is (basis == "cold_estimate" and bool(raw)), details
    if not raw:  # an unknown size is omitted, never printed as zero
        assert "An estimate, not what the engine said: the host has no comparable measurement" in details, details
    assert ("can meet the same refusal" in details if basis == "cold_estimate"
            else "estimated tokens" not in details), details
    assert "has not answered" not in details
    assert "1007 Request contains an invalid argument" in details and "no window" in details


ANSWER = {"serverContent": {"modelTurn": {"parts": [{"text": "Synthetic answer."}]}, "turnComplete": True},
          "usageMetadata": {"promptTokenCount": 71000, "responseTokenCount": 16,
                            "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 71000}]}}


@pytest.mark.parametrize("has_answer", [True, False])
def test_the_readers_own_screen_write_drains_what_it_received_before_the_close(host_world, gemini, monkeypatch,
                                                                              has_answer):
    """GWREV5 Astra 3.2: owner voice activity prompts the reader to send the pending screen frame; in wire order an
    answer with its receipt, then 1007. The reader's own write meets the close with the answer buffered: on a
    connection that is being read the write raises the plain close, so the reader drains both items, settles the
    answer once and ends as the development branch does; with owner activity only it ends input_refused."""
    from ouroboros import call_protocol as cp, live_usage
    from skills.live_conversation.driver import _Call
    from tests.test_gemini_live_boundaries import make_session
    host, billed = host_world.host, []
    monkeypatch.setattr(live_usage, "reserve_live_response", lambda **kw: object())
    monkeypatch.setattr(live_usage, "settle_live_response",
                        lambda reservation, **kw: billed.append(kw["raw_usage"]["promptTokenCount"]))

    async def run():
        session, wire = make_session(gemini)
        native_send, failed_video = wire.send, []

        async def send(raw):
            if "video" in json.loads(raw).get("realtimeInput", {}):
                failed_video.append(True)
                raise refused()
            await native_send(raw)
        session.observe, wire.send = host.observe, send
        await session.open()
        call = _Call(host)

        async def turn():
            await call.connected.wait()
            call.attention.frame(cp.PeerVideo("owner-screen", cp.PEER_OWNER, "image/png", b"frame"))
            wire.put({"voiceActivity": {"type": "ACTIVITY_START"}})
            if has_answer:
                wire.put(ANSWER)
            wire.put(refused())
            await asyncio.Future()
        call.peers = turn
        call.writer = asyncio.create_task(call.save_rows())
        try:
            with pytest.raises(RealtimeSetupError) as raised:
                await asyncio.wait_for(call.consume(session), 15)
            result = (raised.value.code, len(host.completed), host._held_input, billed)
            assert failed_video == [True]
            assert result == (("provider_closed", 1, 71000, [71000]) if has_answer else ("input_refused", 0, 0, [])), result
        finally:
            call.writer.cancel()
            await asyncio.gather(call.writer, return_exceptions=True)
            await session.close()
    asyncio.run(run())


def _two_sockets(host_world, gemini, monkeypatch, action, *, serving_lost=True):
    """A healthy serving socket and a preparing successor whose engine answers its setup image with 1007, read by the
    successor's waiting reader (GWREV5/6 Astra, Sol 3.3; GWREV7: no write classifies).
    ``action``: 'refusal' (the serving socket first answers with a receipt that teaches no density, no owner input),
    'learned' (the serving socket first answers with a usable text receipt),
    'end_first' / 'stop_first' (the owner's End or the task's Stop while the successor's image write is still
    pending). ``serving_lost``: the serving socket is lost just before the successor's image write (#4555). Returns the
    ending, both fits (raw estimate, basis) and the Details."""
    import threading
    import time
    from contextlib import asynccontextmanager
    from ouroboros import call_peers, call_protocol as cp
    from skills.live_conversation.driver import _Call
    from tests._live_wire import Wire
    serving, preparing, opened, progress = Wire(), Wire(), [], {}
    stop = threading.Event()
    waiter = host_world.host.ctx.model_wait_context
    check = waiter.control_reason
    monkeypatch.setattr(waiter, "control_reason", lambda *a, **kw: "owner_stop" if stop.is_set() else check(*a, **kw))
    send = preparing.send

    async def reject_image(raw):
        for turn in json.loads(raw).get("clientContent", {}).get("turns", []):
            if any("inlineData" in part for part in turn["parts"]):
                progress["image_write"] = time.monotonic()
                progress["both_open"] = len(opened) == 2 and not any(wire.closed for wire in opened)
                if action in ("end_first", "stop_first"):
                    await asyncio.Future()  # the owner acts while the successor's image write is pending
                # The driver settles a candidate's refusal while its incumbent serves (the call goes on); only with the
                # incumbent gone is the refusal the call's ending. ``serving_lost`` drops the serving socket first.
                if serving_lost:
                    serving.put(ConnectionClosedError(None, None))
                await send(raw)
                preparing.put(refused())  # the image write succeeds; the close is read, before any generation
                return
        return await send(raw)
    preparing.send = reject_image

    @asynccontextmanager
    async def connect(model):
        wire = (serving, preparing)[len(opened)]
        opened.append(wire)
        async with wire.connect(model) as connection:
            yield connection

    async def until(condition, timeout=20):
        async def poll():
            while not condition():
                await asyncio.sleep(.005)
        await asyncio.wait_for(poll(), timeout)

    async def handler(port):
        port.model = gemini.CATALOG.model("")
        port.turn.native_model = port.model.id
        call = _Call(port)
        running = asyncio.create_task(call.run())
        try:
            await until(lambda: call.connected.is_set() or running.done())
            if running.done():
                return await running
            if action in ("learned", "refusal"):
                # One answered turn gives the handoff its quiet boundary; only a text split calibrates the route.
                count = round(port._connection_view._selected_raw_estimate * 1.17)
                serving.put({"serverContent": ANSWER["serverContent"], "usageMetadata": {
                    "promptTokenCount": count, "responseTokenCount": 16, **({"promptTokensDetails": [
                        {"modality": "TEXT", "tokenCount": count}]} if action == "learned" else {})}})
                await until(lambda: bool(port.completed))
            port.messages.append({"role": "user", "content": [
                {"type": "text", "text": "A synthetic image for the call." + " synthetic room material" * (
                    50 if action == "learned" else 1500)},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]})
            port._context_changed()
            if not serving_lost:  # the handoff waits until the successor's reader has read its refusal (no adoption race)
                quiet = call.quiet

                def classified():
                    task = call.preparing
                    lease = task.result() if task is not None and task.done() and not task.cancelled() and (
                        task.exception() is None) else None
                    return lease is None or lease.reader is None or lease.reader.task.done()
                call.quiet = lambda: classified() and quiet()
            assert call.request_renewal() is not False
            await until(lambda: "image_write" in progress or running.done())
            if action == "end_first":
                port.hub.receive_control("owner", {"type": "bye", "reason": "left"})
                progress["owner_end"] = port.hub.ended_by_owner
            elif action == "stop_first":
                stop.set()
            elif not serving_lost:  # settled at the next quiet boundary; the call goes on until the owner's End
                await until(lambda: running.done() or call.preparing is None and not call.renewing and opened[1].closed)
                progress["serving_after_refusal"] = not running.done() and not serving.closed and len(opened) == 2
                port.hub.receive_control("owner", {"type": "bye", "reason": "left"})
            return await asyncio.wait_for(asyncio.shield(running), 5)
        finally:
            running.cancel()
            await asyncio.gather(running, return_exceptions=True)

    host = host_world.host
    monkeypatch.setattr(call_peers, "get_hub", lambda _: host.hub)
    monkeypatch.setattr(call_peers, "close_hub", lambda *a, **kw: None)
    monkeypatch.setitem(host_world.provider, "session", lambda choice, options, *, observe: gemini.GeminiSession(
        choice, options, connect=connect, observe=observe))
    monkeypatch.setitem(host.turn.feature, "handler", handler)
    host.hub.join(cp.PeerInfo("owner", cp.PEER_OWNER, True, True), 16000)
    _, metadata, _ = host.turn.run(host.ctx, host.messages, host.tools, task=host.task, initial_effort="")
    rows = (json.loads(json.loads(line)["raw"]) for line in host.wire_path.read_text(encoding="utf-8").splitlines())
    fits = [(row["fit"]["measurement"]["raw_input_tokens"], row["fit"]["measurement"]["measurement_basis"])
            for row in rows if row.get("type") == "call.prepared"]
    details = metadata.get("host_notice_row", {}).get("notice", {}).get("details", "")
    assert progress["both_open"] and all(wire.closed for wire in opened) and len(fits) == 2, (progress, fits)
    if action == "end_first":
        assert progress["owner_end"]
    if not serving_lost:
        assert progress["serving_after_refusal"], progress
    return metadata["reason_code"], fits, details


def test_a_refused_successor_ends_the_call_at_once_and_names_its_own_fit(host_world, gemini, monkeypatch):
    """The serving socket is lost and the successor's waiting reader reads the engine's 1007 before any generation; at
    the compulsory handoff its typed refusal ends the call, both leases close, and the Details name the
    successor's own sealed fit, bound to the exception that ended the call: the serving lease's healthy fit never
    overwrites it (GWREV6 Astra 3.2, Sol 3.2)."""
    from ouroboros import live_usage
    monkeypatch.setattr(live_usage, "reserve_live_response", lambda **kw: object())
    monkeypatch.setattr(live_usage, "settle_live_response", lambda reservation, **kw: None)
    reason, fits, details = _two_sockets(host_world, gemini, monkeypatch, "refusal")
    (serving, _), (successor, basis) = fits
    assert reason == "input_refused" and basis == "cold_estimate" and successor != serving, fits
    assert f"the start was {successor:,} estimated tokens" in details and f"{serving:,} estimated" not in details, details


def test_a_refused_successor_while_the_incumbent_serves_is_settled_and_the_call_goes_on(host_world, gemini, monkeypatch):
    """The same 1007 read by the successor's waiting reader while the serving socket is healthy (#4515's original
    schedule) is the candidate's own refusal: it is settled, no third socket opens, the serving connection keeps the
    call and the owner's End ends it ``finished`` (EDGEREV2 5/5: Opus N1, Neon F1, Carbon F1, Grok 1, Astra 3.3)."""
    from ouroboros import live_usage
    monkeypatch.setattr(live_usage, "reserve_live_response", lambda **kw: object())
    monkeypatch.setattr(live_usage, "settle_live_response", lambda reservation, **kw: None)
    reason, fits, _ = _two_sockets(host_world, gemini, monkeypatch, "refusal", serving_lost=False)
    assert reason == "finished" and len(fits) == 2, (reason, fits)


def test_a_refused_successor_on_a_calibrated_route_gets_no_cold_advice(host_world, gemini, monkeypatch):
    """The serving socket first answers with a usable text receipt, so the successor's fit is measured
    (fresh_route_usage): its refusal's Details carry no cold-estimate sentence at all."""
    from ouroboros import capability_evidence, live_usage
    monkeypatch.setattr(capability_evidence, "canonical_evidence_root", lambda: host_world.host.ctx.drive_root)
    monkeypatch.setattr(live_usage, "reserve_live_response", lambda **kw: object())
    monkeypatch.setattr(live_usage, "settle_live_response", lambda reservation, **kw: None)
    reason, fits, details = _two_sockets(host_world, gemini, monkeypatch, "learned")
    assert reason == "input_refused" and [basis for _, basis in fits] == ["cold_estimate", "fresh_route_usage"], fits
    assert "no comparable measurement" not in details and "estimated tokens" not in details, details


@pytest.mark.parametrize("action,reason", [("end_first", "finished"), ("stop_first", "owner_stop")])
def test_the_owner_ends_or_stops_while_a_successor_is_still_preparing(host_world, gemini, monkeypatch, action, reason):
    """Ordered owner rows (GWREV6 Sol 3.3): the owner's End, or the task's Stop, arrives while the successor's image write
    is still pending. The owner's ending is the call's, and both leases close."""
    actual, _, _ = _two_sockets(host_world, gemini, monkeypatch, action)
    assert actual == reason



def test_the_refusal_of_a_first_fit_names_that_fits_size(host_world, gemini, monkeypatch):
    """GWREV5 Astra 3.3, re-pinned by GWREV7: a real first fit's engine answers its setup image with 1007 before any
    generation; the reader types it, and the Details give that fit's own sealed estimate, not a zero or a stale size."""
    from ouroboros import call_peers, call_protocol as cp
    from skills.live_conversation.driver import _Call
    from tests._live_wire import Wire
    wire, progress = Wire(), []
    standard = wire.send

    async def refuse_image(raw):
        turns = json.loads(raw).get("clientContent", {}).get("turns", ())
        if any("inlineData" in part for turn in turns for part in turn.get("parts", ())):
            progress.append("image-write-1007")
            await standard(raw)
            wire.put(refused())  # the image write succeeds; the close is read, before any generation
            return
        return await standard(raw)
    wire.send = refuse_image
    host = host_world.host

    async def handler(port):
        port.model = gemini.CATALOG.model("")
        port.turn.native_model = port.model.id
        port.messages.append({"role": "user", "content": [
            {"type": "text", "text": "A synthetic image for the call."},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]})
        port._context_changed()
        await asyncio.wait_for(_Call(port).run(), 30)
    monkeypatch.setattr(call_peers, "get_hub", lambda _: host.hub)
    monkeypatch.setattr(call_peers, "close_hub", lambda *a, **kw: None)
    monkeypatch.setitem(host_world.provider, "session", lambda choice, options, *, observe: gemini.GeminiSession(
        choice, options, connect=wire.connect, observe=observe))
    monkeypatch.setitem(host.turn.feature, "handler", handler)
    host.hub.join(cp.PeerInfo("owner", cp.PEER_OWNER, True, True), 16000)
    _, metadata, _ = host.turn.run(host.ctx, host.messages, host.tools, task=host.task, initial_effort="")
    prepared = [json.loads(json.loads(line)["raw"]) for line in host.wire_path.read_text().splitlines()]
    fits = [row["fit"]["measurement"] for row in prepared if row.get("type") == "call.prepared"]
    assert progress == ["image-write-1007"] and metadata["reason_code"] == "input_refused"
    assert len(fits) == 1 and fits[0]["measurement_basis"] == "cold_estimate", fits
    details = metadata["host_notice_row"]["notice"]["details"]
    assert f"the start was {fits[0]['raw_input_tokens']:,} estimated tokens" in details, details


def _refused_after_catchup(host_world, gemini, monkeypatch, tail_chars, witness=None):
    """A prepared connection, an optional room row appended after its acknowledged setup (a successful catch-up), then
    an engine 1007 the reader reads before any generation. Returns the opening's sealed measurement, the fit bound to
    the refusal and the Details. ``witness``: one route density witness of that size, recorded before the fit."""
    from ouroboros import capability_evidence as ce, realtime_setup as fit
    from ouroboros.contracts.live_conversation import LiveOptions
    from ouroboros.provider_models import normalize_model_identity
    from tests._live_wire import Wire
    host, wire = host_world.host, Wire()
    host._session_opened = True
    host.model = gemini.CATALOG.model("")
    host.turn.native_model = host.model.id
    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: host.ctx.drive_root)
    if witness:
        candidate = fit.session_candidate

        def witnessed(view, factory, options, *, observation_fp=None):
            from ouroboros.density_identity import realtime_scope

            tokenizer = realtime_scope(view.turn.route, view.turn.native_model)
            ce.record_token_density(view.ctx.drive_root, normalize_model_identity(view.turn.model),
                route_fp=observation_fp, view_kind=view.plan.view_kind, basis=ce.MAIN_DENSITY_BASIS,
                prompt_chars=witness * 4, prompt_tokens=round(witness * 1.17), source="live_text_usage",
                tokenizer=tokenizer)
            return candidate(view, factory, options, observation_fp=observation_fp)
        monkeypatch.setattr(fit, "session_candidate", witnessed)
    monkeypatch.setitem(host_world.provider, "session", lambda choice, options, *, observe: gemini.GeminiSession(
        choice, options, connect=wire.connect, observe=observe))

    async def run():
        lease = await host.prepare_session(LiveOptions())
        opened = lease.view._prepared_view[0]["fit"]["measurement"]
        if tail_chars:
            await host.observe_context({"role": "user", "content": "x" * tail_chars})

        async def consume(active):
            wire.put(refused())
            while True:
                await active.receive()
        try:
            with pytest.raises(RealtimeSetupError) as raised:
                await asyncio.wait_for(lease.run(consume), 8)
            assert raised.value.code == "input_refused"
            details = fit.ending_notice(host, "input_refused", str(raised.value),
                                        raised.value.refused_fit)["notice"]["details"]
            return (opened["raw_input_tokens"], opened["measurement_basis"]), raised.value.refused_fit, details
        finally:
            await lease.close()
    return asyncio.run(run())


@pytest.mark.parametrize("tail_chars", [0, 18_000])
def test_a_refusal_after_a_catch_up_reports_the_openings_own_size(host_world, gemini, monkeypatch, tail_chars):
    """GWREV7 Astra 3.2: a successful catch-up re-measures the lease's view (setup plus tail), so a refusal read after it
    reported that later size as "the start". The opening's size and basis are sealed with its request and bound to
    the refusal; with or without a tail the Details name the opening."""
    opened, bound, details = _refused_after_catchup(host_world, gemini, monkeypatch, tail_chars)
    assert bound == opened, (bound, opened)
    assert f"the start was {opened[0]:,} estimated tokens" in details, details


@pytest.mark.parametrize("witness", [5_100, 22_000])
def test_a_catch_up_cannot_flip_the_calibration_advice(host_world, gemini, monkeypatch, witness):
    """The same catch-up could move the size out of (5,100 witness) or into (22,000 witness) a comparable range and flip
    the advice in opposite directions. The sealed basis is the opening's: measured with the 5,100 witness (no cold
    advice), cold with the 22,000 one (cold advice)."""
    opened, bound, details = _refused_after_catchup(host_world, gemini, monkeypatch, 18_000, witness)
    assert bound == opened and opened[1] == ("fresh_route_usage" if witness == 5_100 else "cold_estimate"), opened
    assert ("no comparable measurement" in details) is (witness == 22_000), details


@pytest.mark.parametrize("error_kind", ["terminal", "network"])
def test_a_preparing_successors_own_close_never_waits_on_the_serving_socket(host_world, gemini, monkeypatch, error_kind):
    """GWREV8 Astra 3.1/3.2: while the incumbent serves (the owner is speaking), a prepared successor's setup-image write
    meets the engine's 1007, or loses its network. That is the candidate's own failure: it crosses the preparation
    boundary as the engine's ordinary provider close (or a transport loss) and is settled (#4555): the incumbent keeps
    serving, never waits on its own healthy reader for it, no further socket opens from the same receipt, and the
    owner's End ends the call ``finished``."""
    from contextlib import asynccontextmanager
    from ouroboros import call_peers, call_protocol as cp
    from skills.live_conversation.driver import _Call
    from tests._live_wire import Wire
    serving, pending, fallback = Wire(), Wire(), Wire()
    opened, state = [], {}

    @asynccontextmanager
    async def connect(model):
        wire = (serving, pending, fallback)[len(opened)]
        opened.append(wire)
        async with wire.connect(model) as live:
            yield live
    send = pending.send

    async def send_image(raw):
        if "clientContent" in json.loads(raw):
            state["image_write_failed"] = True
            raise ConnectionClosedError(Close(1007, "successor-image"), None) if error_kind == "terminal" else (
                ConnectionClosedError(None, None))
        return await send(raw)
    pending.send = send_image

    async def until(condition, timeout=20):
        async def poll():
            while not condition():
                await asyncio.sleep(.005)
        await asyncio.wait_for(poll(), timeout)

    async def handler(port):
        port.model = gemini.CATALOG.model("")
        port.turn.native_model = port.model.id
        call = _Call(port)
        task = asyncio.create_task(call.run())
        try:
            await until(lambda: call.connected.is_set() or task.done())
            if task.done():
                return await task
            serving.put({"voiceActivity": {"type": "ACTIVITY_START"}})  # the incumbent is hearing the owner
            await until(lambda: call.input_open)
            await port.observe_context({"role": "user", "content": [
                {"type": "text", "text": "A synthetic image for the call."},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]})
            call.request_renewal()
            await until(lambda: task.done() or (pending.closed and call.preparing is None and not call.renewing))
            await asyncio.sleep(.2)  # an observation period: a re-ask from the same receipt would open a third socket
            state["settled"] = len(opened) == 2 and not serving.closed and not task.done()
            port.hub.receive_control("owner", {"type": "bye", "reason": "left"})
            return await asyncio.wait_for(asyncio.shield(task), 8)  # at once: nothing waits on the healthy incumbent
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    host = host_world.host
    monkeypatch.setattr(call_peers, "get_hub", lambda _: host.hub)
    monkeypatch.setattr(call_peers, "close_hub", lambda *a, **kw: None)
    monkeypatch.setitem(host_world.provider, "session", lambda choice, options, *, observe: gemini.GeminiSession(
        choice, options, connect=connect, observe=observe))
    monkeypatch.setitem(host.turn.feature, "handler", handler)
    host.hub.join(cp.PeerInfo("owner", cp.PEER_OWNER, True, True), 16000)
    words, metadata, _ = host.turn.run(host.ctx, host.messages, host.tools, task=host.task, initial_effort="")
    print("SUCCESSOR_CLOSE", error_kind, metadata["reason_code"], repr(words), flush=True)
    assert state["image_write_failed"] and all(wire.closed for wire in opened), (state, [w.closed for w in opened])
    assert state["settled"] and metadata["reason_code"] == "finished", (state, metadata, words)
