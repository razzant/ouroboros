"""The write that carries a host-marked row is that row's last word, in each bundled voice adapter.

A source row of the host's held notes keeps its exact binding (``HOST_TEXT_SHA_KEY``) on its way to a voice engine. An
adapter that declares ``checks_rows_at_write`` asks the host again inside the write that carries such a row, as the last
await before the socket write (``JsonSession.write_rows``), and records the row (``hold_context``) only after that
row's own last write. An answer's snapshot of those records (``capture_response_context``) is a separate observation.

Each adapter runs here on a local wire double: no provider, network or voice. Every row is fictional.
"""
import asyncio
import base64
import copy
import json
from types import SimpleNamespace

import pytest

from ouroboros import held_note_relay
from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, HOST_TEXT_SHA_KEY, bound_host_row
from ouroboros.contracts.live_conversation import ContextUpdate, LiveOptions, ToolOutputs
from ouroboros.contracts.realtime import RealtimeSetupError
from ouroboros.held_note_relay import HEAD_CHANGES_KIND, SOURCE_ROWS_KIND
from ouroboros.realtime_session import JsonSession
from ouroboros.realtime_setup import loaded_provider, rows_for_engine
from tests._grok_openai_wire import Wire, make
from tests._grok_openai_wire import deny_network as deny_network
from tests._grok_openai_wire import providers as providers
from tests.test_held_note_relay import world as world
from tests.test_live_conversation import ENGINES, VoiceWire
from tests.test_live_conversation import packages as packages
from tests.test_live_provider_boundaries import selected
from tests.test_openai_realtime_transcription import REFUSED_CODE

FICTIONAL = "A fictional neighbour said the kettle is blue."
LATER = "A fictional neighbour said the kettle is green now."
MAIL = {"role": "user", "content": "A fictional owner asks about the kettle."}
ITEMS = [pair for pair in ENGINES if pair[1] != "gemini"]  # a row is its own item there; Gemini's turn holds an update
PCM = base64.b64encode(b"\x00\x00" * 480).decode()


def _marked(text):
    """A source row as the host hands it to an adapter: its text, with the binding kept as the delivery mark."""
    [row] = rows_for_engine([bound_host_row(SOURCE_ROWS_KIND, text)], vision=True, schemas=[])
    assert isinstance(row[HOST_TEXT_SHA_KEY], str)
    return row


def _head(text):
    """A head row of the same relay: host text that carries no mark, so no write of it asks the host anything."""
    [row] = rows_for_engine([bound_host_row(HEAD_CHANGES_KIND, text)], vision=True, schemas=[])
    assert HOST_TEXT_SHA_KEY not in row
    return row


async def _serving(name, engine, wire, *, check=None, before=None, line=None):
    """An opened session of ``engine`` on ``wire``, with the host's checks bound as a lease binds them (``line``: the
    call's allowance, which the feature sets before the opening where pictures share the socket with speech)."""
    session = loaded_provider(name + ":" + engine)["session"](
        selected(), LiveOptions(), connect=wire.connect, observe=lambda *_: None)
    assert session.checks_rows_at_write is True
    session._before_context_write, session.line = check, line
    if before is not None:
        session.before_answer_context = before
    await session.open()
    await session.receive()
    return session


async def _quiet(session, wait=.1):
    """Read until the wire is silent: every acknowledgement is taken, and what it released is written."""
    while True:
        try:
            await asyncio.wait_for(session.receive(), wait)
        except asyncio.TimeoutError:
            return


def _texts(frames):
    """The text of every message item among ``frames``, in the order they were written."""
    return [part["text"] for frame in frames if frame.get("type") == "conversation.item.create"
            for part in frame["item"].get("content", []) if "text" in part]


class MeasuredWire(VoiceWire):
    """The same wire with what a socket needs to measure its own writes: a transport whose bytes can be counted, and
    pings. Once a message that carries ``closes_after`` has left, the next ping finds the socket closed."""
    def __init__(self, engine):
        super().__init__(engine, None)
        self.transport, self.closes_after, self.gone = SimpleNamespace(write=lambda data: None), None, False

    async def ping(self):
        if self.gone:
            raise ConnectionError("the fictional socket closed")
        return asyncio.get_running_loop().create_future()

    async def send(self, raw):
        await super().send(raw)
        self.transport.write(raw.encode())
        self.gone = self.closes_after is not None and self.closes_after in raw


def _asks(engine, frames):
    """How many of ``frames`` ask this engine for an answer."""
    if engine == "gemini":
        return sum(bool(frame.get("clientContent", {}).get("turnComplete")) for frame in frames)
    return sum(frame.get("type") == "response.create" for frame in frames)


async def _owed_tool_result(engine, wire, session):
    """The id of a tool call this engine waits on: its result is the boundary that owes an answer."""
    if engine != "gemini":
        return "call-1"
    wire.start_tool()  # Gemini answers only a call it made
    while "read-1" not in session.calls:
        await asyncio.wait_for(session.receive(), .1)
    return "read-1"


# --- a queued update -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name,engine", ITEMS)
def test_a_link_removed_while_the_head_ahead_is_written_keeps_its_source_row_unwritten(packages, world, name, engine):
    """The relay itself: its head and its source row leave in one update. The link goes while the head's item is on its
    way, so the source row's own write finds it gone: the head keeps its receipt, the row is neither written nor
    recorded, and the host knows it was not delivered (``_unwritten_held``: its positions are owed again)."""
    from ouroboros.live_context_view import queued_context_rows
    from tests.test_held_note_relay import LINK, _connect, _ctx, _note, _said

    _connect(world)
    _note(world, "team-page", "The fictional kettle page.\n", sources=[LINK])
    ctx, canonical = _ctx(world), []
    edition = "The fictional kettle page, second edition.\n"
    _note(world, "team-page", edition)
    _said(world, FICTIONAL)
    assert held_note_relay.append_held_changes(ctx, canonical)
    assert [row[HOST_CONTEXT_KIND_KEY] for row in canonical] == [HEAD_CHANGES_KIND, SOURCE_ROWS_KIND]
    head, source = rows_for_engine(canonical, vision=True)
    assert HOST_TEXT_SHA_KEY not in head and isinstance(source[HOST_TEXT_SHA_KEY], str)
    assert "second edition" in head["content"] and FICTIONAL in source["content"]

    class Unlinking(VoiceWire):
        async def send(self, raw):
            if "second edition" in raw and json.loads(raw).get("type") == "conversation.item.create":
                _note(world, "team-page", edition, sources=[])
            await super().send(raw)

    async def run():
        wire, checks = Unlinking(engine, None), []
        host = SimpleNamespace(ctx=ctx, messages=canonical, _tools_lock=asyncio.Lock())
        view = host._connection_view = SimpleNamespace(_connection_owner=host, _opening_held=frozenset())

        async def check(rows):
            checks.append(tuple(rows))
            return await queued_context_rows(view, rows)

        session = view._context_session = await _serving(name, engine, wire, check=check)
        try:
            opened = len(wire.sent)
            await session.send(ContextUpdate((head, source), respond=False))
            await _quiet(session)
            frames = json.dumps(wire.sent[opened:])
            assert "second edition" in frames and FICTIONAL not in frames
            assert head in session.held_context_rows and source not in session.held_context_rows
            assert host._unwritten_held == {source[HOST_TEXT_SHA_KEY]}
            assert checks == [(source,)], "one read, of the marked row alone, at the write that would carry it"
            assert _asks(engine, wire.sent[opened:]) == 0 and HOST_TEXT_SHA_KEY not in frames
        finally:
            await session.close()

    asyncio.run(run())


@pytest.mark.parametrize("name,engine", ENGINES)
def test_rows_written_before_a_later_write_fails_keep_their_receipts(packages, name, engine):
    """Valid sends, then a late error. A row whose own write went is recorded then and there, so the write that fails
    after it takes no receipt back; a receipt is not an answer's snapshot, and none was taken."""
    first, plain, last = _marked(FICTIONAL), dict(MAIL), _marked(LATER)

    class Failing(VoiceWire):
        async def send(self, raw):
            if LATER in raw:
                raise ConnectionError("the fictional socket closed")
            await super().send(raw)

    async def run():
        wire, checks = Failing(engine, None), []

        async def check(rows):
            checks.append(tuple(rows))
            return rows

        session = await _serving(name, engine, wire, check=check)
        try:
            opened = len(wire.sent)
            with pytest.raises(ConnectionError):
                await session.send(ContextUpdate((first, plain, last), respond=False))
            frames, held = json.dumps(wire.sent[opened:]), session.held_context_rows
            if engine == "gemini":  # its one write carries the whole update: nothing went, nothing is recorded
                assert checks == [(first, plain, last)] and wire.sent[opened:] == []
                assert all(row not in held for row in (first, plain, last))
            else:
                assert frames.index(FICTIONAL) < frames.index(MAIL["content"]) and LATER not in frames
                assert first in held and plain in held and last not in held
                assert checks == [(first,), (last,)], "each marked row is read at its own write, the owner's words never"
            assert session.response_context_rows == {}
        finally:
            await session.close()

    asyncio.run(run())


@pytest.mark.parametrize("name,engine", ENGINES)
def test_a_row_whose_read_met_a_beginning_answer_waits_for_its_end_and_is_not_that_answers(packages, name, engine):
    """The provider opens an answer while the host reads. The adapter's own boundary is read again after the host's:
    the row and the owner's words behind it wait in order, go after that answer has ended, and only the next answer's
    snapshot holds them."""
    row = _marked(FICTIONAL)

    async def run():
        wire, checks, reader = VoiceWire(engine, None), [], []

        async def check(rows):
            checks.append(tuple(rows))
            if len(checks) == 1:
                wire.put({"serverContent": {"modelTurn": {"parts": [{"inlineData": {
                    "mimeType": "audio/pcm;rate=24000", "data": PCM}}]}}} if engine == "gemini" else
                    {"type": "response.created", "response": {"id": "during-read"}})
                reader.append(asyncio.create_task(session.receive()))  # the call's reader takes it meanwhile
                for _ in range(50):
                    await asyncio.sleep(0)
            return rows

        session = await _serving(name, engine, wire, check=check)
        try:
            opened = len(wire.sent)
            await session.send(ContextUpdate((row, dict(MAIL))))
            assert "response_started" in [event.kind for event in await asyncio.wait_for(reader[0], 1)]
            assert wire.sent[opened:] == [] and row not in session.held_context_rows, "it waits; nothing was written"
            wire.put({"usageMetadata": {"promptTokenCount": 120, "responseTokenCount": 12},
                      "serverContent": {"turnComplete": True}} if engine == "gemini" else
                     {"type": "response.done", "response": {"id": "during-read", "status": "completed", "output": []}})
            await _quiet(session)
            if engine == "gemini":
                wire.answer()  # this wire answers a turn only when told to
                await _quiet(session)
            frames = json.dumps(wire.sent[opened:])
            assert frames.count(FICTIONAL) == 1 and frames.index(FICTIONAL) < frames.index(MAIL["content"])
            assert _asks(engine, wire.sent[opened:]) == 1
            assert len(checks) == 2 and checks[0] == checks[1], "read again at the write that carried it"
            assert checks[0] == ((row, MAIL) if engine == "gemini" else (row,))
            began, asked = list(session.response_context_rows.values())
            assert row not in began and MAIL not in began, "the answer that began during the read never held it"
            assert row in asked and MAIL in asked and row in session.held_context_rows
        finally:
            await session.close()

    asyncio.run(run())


LONG = "A fictional neighbour said the kettle is blue. " * 6000  # OpenAI takes text 256,000 characters an item
PARTS = [LONG[:256000], LONG[256000:]]
RESULT = {"role": "tool", "tool_call_id": "call-1", "content": "A fictional function result."}


def test_openai_reads_a_row_again_before_every_item_that_carries_it(packages):
    """A row longer than one item goes as several, each its own awaited write. The host is asked inside every one of
    them, each time with what is on the wire so far, and the row is recorded only after its last item went."""
    long = _marked(LONG)
    assert all(PARTS) and len(PARTS[1]) <= 256000

    async def run():
        wire, checks = VoiceWire("openai", None), []

        async def check(rows):
            checks.append((tuple(rows), _texts(wire.sent[opened:]), long in session.held_context_rows))
            return rows

        session = await _serving("openai_realtime", "openai", wire, check=check)
        try:
            opened = len(wire.sent)
            await session.send(ContextUpdate((long, dict(MAIL)), respond=False))
            await _quiet(session)
            assert checks == [((long,), [], False), ((long,), PARTS[:1], False)], "one read an item, no early record"
            assert _texts(wire.sent[opened:]) == [*PARTS, MAIL["content"]]
            assert session.held_context_rows.count(long) == 1 and MAIL in session.held_context_rows
        finally:
            await session.close()

    asyncio.run(run())


@pytest.mark.parametrize("through", ["a-queued-update", "an-answers-context"])
def test_openai_leaves_a_later_item_unwritten_once_the_link_went_between_items(packages, through):
    """The link goes while the row's first item is on its way. Its second item asks again and is not written: the
    first stays one written item, sent once and never a recorded row, and no answer's snapshot holds the row. The
    owner's words behind it go and are recorded, and an owed answer is asked for once."""
    long = _marked(LONG)

    async def run():
        gone, checks = [], []

        class Unlinking(VoiceWire):
            async def send(self, raw):
                if FICTIONAL in raw:
                    gone.append(True)
                await super().send(raw)

        async def check(rows):
            checks.append(tuple(rows))
            return () if gone else rows

        async def before():
            return [long, dict(MAIL)]

        wire, answers = Unlinking("openai", None), through == "an-answers-context"
        session = await _serving("openai_realtime", "openai", wire, check=check, before=before if answers else None)
        try:
            opened = len(wire.sent)
            await session.send(ToolOutputs((dict(RESULT),), (), ()) if answers else
                               ContextUpdate((long, dict(MAIL)), respond=False))
            await _quiet(session)
            assert _texts(wire.sent[opened:]) == [PARTS[0], MAIL["content"]], "the second item never left"
            assert checks == [(long,), (long,)], "asked at the first item and again at the second"
            assert long not in session.held_context_rows and MAIL in session.held_context_rows
            assert _asks("openai", wire.sent[opened:]) == len(session.response_context_rows) == int(answers)
            assert all(long not in held and MAIL in held for held in session.response_context_rows.values())
        finally:
            await session.close()

    asyncio.run(run())


def test_openai_row_that_waits_at_a_later_item_goes_on_from_that_item(packages):
    """The provider opens an answer while the host reads for the row's second item. That item waits with the rows
    behind it, the first is not sent again, and the row is recorded once its last item went after that answer's end:
    only the next answer's snapshot holds it."""
    long = _marked(LONG)

    async def run():
        wire, checks, reader = VoiceWire("openai", None), [], []

        async def check(rows):
            checks.append(tuple(rows))
            if len(checks) == 2:  # the answer's opening reaches the socket ahead of the first item's acknowledgement
                acknowledged = [wire.events.get_nowait() for _ in range(wire.events.qsize())]
                wire.put({"type": "response.created", "response": {"id": "during-read"}})
                for event in acknowledged:
                    wire.put(event)
                reader.append(asyncio.create_task(session.receive()))  # the call's reader takes it meanwhile
                for _ in range(50):
                    await asyncio.sleep(0)
            return rows

        session = await _serving("openai_realtime", "openai", wire, check=check)
        try:
            opened = len(wire.sent)
            await session.send(ContextUpdate((long, dict(MAIL))))
            assert "response_started" in [event.kind for event in await asyncio.wait_for(reader[0], 1)]
            assert _texts(wire.sent[opened:]) == PARTS[:1] and long not in session.held_context_rows, "it waits"
            wire.put({"type": "response.done", "response": {"id": "during-read", "status": "completed", "output": []}})
            await _quiet(session)
            assert _texts(wire.sent[opened:]) == [*PARTS, MAIL["content"]], "from the item that waited: no part twice"
            assert checks == [(long,)] * 3, "the second item was read again at the write that carried it"
            assert _asks("openai", wire.sent[opened:]) == 1 and session.held_context_rows.count(long) == 1
            began, asked = list(session.response_context_rows.values())
            assert long not in began and MAIL not in began, "the answer that began during the read never held it"
            assert long in asked and MAIL in asked
        finally:
            await session.close()

    asyncio.run(run())


def test_gemini_records_a_measured_update_the_socket_took_though_its_measurement_failed(packages):
    """An update that shows a picture holds the line like any picture: Gemini's one message goes between two pings.
    The socket closing at the second ends the connection with its own error; the message had left, so its rows are
    recorded as written. No answer's snapshot holds them: that stays a separate observation."""
    from skills.live_conversation.uplink import Uplink

    row = _marked(FICTIONAL)
    shown = {"role": "user", "content": [{"type": "text", "text": "A fictional picture of the kettle."}, {
        "type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + PCM}}]}

    async def run():
        wire, checks = MeasuredWire("gemini"), []

        async def check(rows):
            checks.append(tuple(rows))
            return rows

        session = await _serving("gemini_live", "gemini", wire, check=check, line=Uplink())
        try:
            assert session.fences, "this socket measures its picture writes"
            opened, held, wire.closes_after = len(wire.sent), len(session.held_context_rows), FICTIONAL
            with pytest.raises(ConnectionError):
                await session.send(ContextUpdate((row, shown), respond=False))
            [frame] = wire.sent[opened:]
            assert FICTIONAL in json.dumps(frame) and "inlineData" in json.dumps(frame)
            assert len(checks) == 1 and row in checks[0]
            assert row in session.held_context_rows and len(session.held_context_rows) == held + 2
            assert session.response_context_rows == {}
        finally:
            await session.close()

    asyncio.run(run())


# --- an answer's context ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name,engine", ITEMS)
def test_an_answers_context_is_read_and_recorded_row_by_row(packages, name, engine):
    """The rows an owed answer brings are written one by one. A link that goes while the first is on its way leaves
    the second unwritten and unrecorded; the first keeps its receipt and the answer is asked for once."""
    first, second, gone = _marked(FICTIONAL), _marked(LATER), []

    class Unlinking(VoiceWire):
        async def send(self, raw):
            if FICTIONAL in raw:
                gone.append(True)
            await super().send(raw)

    async def run():
        wire, checks, reads = Unlinking(engine, None), [], []

        async def check(rows):
            checks.append(tuple(rows))
            return () if gone else rows

        async def before():
            reads.append(True)
            return [first, second]

        session = await _serving(name, engine, wire, check=check, before=before)
        try:
            opened = len(wire.sent)
            result = {"role": "tool", "tool_call_id": "call-1", "content": "A fictional function result."}
            await session.send(ToolOutputs((result,), (), ()))
            await _quiet(session)
            frames = json.dumps(wire.sent[opened:])
            assert FICTIONAL in frames and LATER not in frames and HOST_TEXT_SHA_KEY not in frames
            assert _asks(engine, wire.sent[opened:]) == 1
            assert frames.index(FICTIONAL) < frames.index("response.create")
            assert first in session.held_context_rows and second not in session.held_context_rows
            [answered] = session.response_context_rows.values()
            assert first in answered and second not in answered
            assert len(reads) == 1 and checks == [(first,), (second,)]
        finally:
            await session.close()

    asyncio.run(run())


# --- rows the host did not mark ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("name,engine", ENGINES)
def test_ordinary_rows_heads_and_tool_results_never_ask_the_host(packages, name, engine):
    head, later_head = _head("A fictional page changed its first line."), _head("A fictional page changed again.")

    async def run():
        wire, asked = VoiceWire(engine, None), []

        async def check(rows):
            asked.append(tuple(rows))
            return rows

        async def before():
            return [later_head]

        session = await _serving(name, engine, wire, check=check, before=before)
        try:
            opened = len(wire.sent)
            await session.send(ContextUpdate((head, dict(MAIL)), respond=False))
            await _quiet(session)
            call = await _owed_tool_result(engine, wire, session)
            result = {"role": "tool", "tool_call_id": call, "content": "A fictional function result."}
            await session.send(ToolOutputs((result,), (), ()))
            await _quiet(session)
            frames = json.dumps(wire.sent[opened:])
            assert asked == [], "no write of an unmarked row reads the host's links"
            assert all(text in frames for text in (head["content"], MAIL["content"], result["content"]))
            assert (later_head["content"] in frames) is (engine != "gemini")  # Gemini's own turn owes no host read
            assert all(row in session.held_context_rows for row in (head, MAIL, result))
        finally:
            await session.close()

    asyncio.run(run())


# --- a host from before the checked writes ---------------------------------------------------------------------------

@pytest.mark.parametrize("name,engine", ENGINES)
def test_an_adapter_opens_and_delivers_on_a_host_whose_session_has_no_checked_writes(packages, monkeypatch, name, engine):
    """``write_rows`` and ``write_opening_rows`` are this host's. An adapter updated alone meets a ``JsonSession``
    without them: it opens and delivers every row through that session's plain writes, as before."""
    for added in ("write_rows", "write_opening_rows"):
        monkeypatch.delattr(JsonSession, added)
    row = _marked(FICTIONAL)

    async def run():
        wire = VoiceWire(engine, None)
        session = loaded_provider(name + ":" + engine)["session"](
            selected(), LiveOptions(), connect=wire.connect, observe=lambda *_: None)
        try:
            await session.open()
            assert [event.kind for event in await session.receive()] == ["ready"]
            opened = len(wire.sent)
            assert "Keep my complete words." in json.dumps(wire.sent[:opened])
            await session.send(ContextUpdate((row, dict(MAIL))))
            await _quiet(session)
            frames = json.dumps(wire.sent[opened:])
            assert frames.index(FICTIONAL) < frames.index(MAIL["content"]) and _asks(engine, wire.sent[opened:]) == 1
            assert row in session.held_context_rows and MAIL in session.held_context_rows
            assert HOST_TEXT_SHA_KEY not in frames
        finally:
            await session.close()

    asyncio.run(run())


# --- the opening ------------------------------------------------------------------------------------------------------

def test_openais_one_setup_retry_is_a_write_of_its_own_that_asks_the_host_again(providers):
    """The transcriber refuses the setup's one language code and the setup is written once more without it (#4446).
    Both writes carry the same selected row: where the host guards it, each asks as its own last await, and a row
    gone stale between them leaves the retry unwritten."""
    class RefusedAtSetup(Wire):
        async def send(self, raw):
            event = json.loads(raw)
            if event.get("event_id") == "setup_session" and event.get("type") == "session.update":
                self.sent.append(event)
                refusal = copy.deepcopy(REFUSED_CODE)
                refusal["error"]["event_id"] = event["event_id"]
                self.put(refusal)
                return
            await super().send(raw)

    async def run(stale):
        adapter, wire = make(providers, "openai", LiveOptions(languages=("ru-RU",)), wire=RefusedAtSetup())
        asked = []

        async def check():
            asked.append(len(wire.sent))
            if stale and len(asked) == 2:
                raise RealtimeSetupError("prepared_stale", "a sealed source row is no longer heard")

        adapter._before_opening_write, adapter._opening_unproved = check, frozenset({0})  # the setup's selected row
        try:
            if stale:
                with pytest.raises(RealtimeSetupError) as refused:
                    await adapter.open()
                assert refused.value.code == "prepared_stale"
            else:
                await adapter.open()
            setups = [event.get("event_id") for event in wire.sent if event["type"] == "session.update"]
            assert asked == [0, 1], "once before the setup, once more before its retry; no other opening write asks"
            assert setups == (["setup_session"] if stale else ["setup_session", "setup_session_unpinned", None])
        finally:
            await adapter.close()

    asyncio.run(run(False))
    asyncio.run(run(True))
