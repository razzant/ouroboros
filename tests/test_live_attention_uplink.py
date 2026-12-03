"""What a shared picture costs a slow upload, and what the voice is told (razzant/ouroboros#2466).

Attention is driven directly with a seeing fake host and a session that fences its pictures. The allowance's
arithmetic has its own checks; here a fence's report is emulated by settling the in-flight picture and setting
the outcome the arithmetic would have reached (`answered`), on the uplink's own fake clock.
"""
import asyncio
import base64
import io
import json
import random
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

from ouroboros.contracts.live_conversation import Audio, LiveOptions, ToolOutputs, Video
from skills.live_conversation import attention as module
from skills.live_conversation.attention import SLOW_LOOK, Attention
from skills.live_conversation.uplink import PROBE_BYTES, Uplink, price
from tests._grok_openai_wire import Wire as OpenAIWire, deny_network as deny_network, make, providers as providers
from tests._live_conversation_host import Host
from tests._live_wire import Wire as GeminiWire, selected as gemini_selected
from tests.test_gemini_live_boundaries import gemini as gemini

LOOK = {'see': None, 'look': True, 'revisit_after_s': None}


def picture(seed=1, size=(512, 384)):
    """A screen-like picture: flat ground with scattered coloured boxes, as the page sends it."""
    rng = random.Random(seed)
    image = Image.new('RGB', size, (240, 240, 240))
    draw = ImageDraw.Draw(image)
    for _ in range(400):
        x, y = rng.randrange(size[0]), rng.randrange(size[1])
        draw.rectangle((x, y, x + rng.randrange(4, 40), y + rng.randrange(2, 12)),
                       fill=(rng.randrange(256), rng.randrange(256), rng.randrange(256)))
    out = io.BytesIO()
    image.save(out, 'JPEG', quality=85)
    return out.getvalue()


SCREEN = picture(1)
WHOLE = price(SCREEN, deflate=False)  # what the page's own bytes cost the socket


def pixels(data):
    with Image.open(io.BytesIO(data)) as opened:
        return opened.size


class Session:
    """A socket that fences pictures: each one is in flight until the test answers it."""
    fences, compresses = True, False

    def __init__(self, attention):
        self.attention, self.sent = attention, []

    async def send(self, command):
        if isinstance(command, Video):
            self.attention.uplink.launched()  # the real session launches a fenced picture on its line
        self.sent.append(command)


def answered(attention, *, allowance=None, bound=None):
    """The fence of the picture in flight reported; the allowance it led to is set as given."""
    line = attention.uplink
    line.lost()
    if allowance is not None:
        line.allowance = allowance
    if bound is not None:
        line.bound = bound


def call(now, *, mode='turns'):
    host = Host()
    told = []
    host.hub.send_video = lambda status, kind: told.append((status, kind))
    attention = Attention(host)
    attention.uplink = Uplink(lambda: now[0])
    attention.mode = mode
    session = Session(attention)
    attention.session = session
    attention.frame(SimpleNamespace(peer_id='owner', data=SCREEN, mime='image/jpeg'))
    attention.kinds['owner'] = 'screen'
    return attention, session, told


def shown(session):
    return [command for command in session.sent if isinstance(command, Video)]


# -- 1. a transport that cannot fence -----------------------------------------------------------------
@pytest.mark.parametrize('fences', [False, None], ids=['fences-false', 'no-attribute'])
def test_a_session_that_cannot_fence_gets_the_pages_own_video_as_before(fences):
    async def scenario():
        attention, _, _ = call([0.0])
        sent = []

        class Legacy:
            async def send(self, command):
                sent.append(command)

        legacy = Legacy()
        if fences is not None:
            legacy.fences = fences
        attention.uplink.allowance = 1000.0  # even a limited line changes nothing on such a transport
        await attention.deliver(legacy)
        assert sent == [attention.frames['owner']] and type(sent[0]) is Video
        assert attention.seen['owner'] and attention.owed == {}
        await attention.deliver(legacy)
        assert len(sent) == 1, 'seen once delivered'
    asyncio.run(scenario())


# -- 2. an unlimited line -----------------------------------------------------------------------------
def test_an_unlimited_line_sends_the_pages_bytes_untouched_and_owes_nothing(monkeypatch):
    def refused(*_args, **_kwargs):
        raise AssertionError('an unlimited line decodes and prices nothing')

    monkeypatch.setattr(module, 'fit', refused)

    async def scenario():
        attention, session, _ = call([0.0])
        await attention.deliver(session)
        assert session.sent == [Video(SCREEN, 'image/jpeg', 'owner')]
        assert attention.seen['owner'] and attention.owed == {}
    asyncio.run(scenario())


# -- 3. a limited line --------------------------------------------------------------------------------
def test_a_limited_line_sends_a_smaller_rendition_and_keeps_the_picture_owed():
    async def scenario():
        attention, session, _ = call([0.0])
        attention.uplink.allowance = WHOLE / 3
        await attention.deliver(session)
        (sent,) = shown(session)
        assert sent.data != SCREEN and sent.source == 'owner'
        assert price(sent.data, deflate=False) <= WHOLE / 3
        assert 'owner' not in attention.seen
        owed = attention.owed['owner']
        assert owed.frame.data == SCREEN and owed.price == price(sent.data, deflate=False)
        assert attention.uplink.flying == 1
    asyncio.run(scenario())


# -- 4. the climb -------------------------------------------------------------------------------------
def test_a_raised_allowance_climbs_to_the_exact_original_without_a_new_frame():
    now = [0.0]

    async def scenario():
        attention, session, _ = call(now)
        attention.uplink.allowance = WHOLE / 4
        await attention.deliver(session)
        assert await attention.tend(session) == [] and len(shown(session)) == 1, 'never under an outstanding fence'
        answered(attention, allowance=WHOLE / 2, bound=False)
        attention.uplink.free_at = now[0] + 3  # the speech that queued behind it has not caught up yet
        await attention.tend(session)
        assert len(shown(session)) == 1, 'never before the payback'
        now[0] += 3
        await attention.tend(session)
        first, second = shown(session)
        assert price(second.data, deflate=False) > price(first.data, deflate=False) and second.data != SCREEN
        answered(attention, allowance=WHOLE * 2, bound=False)
        await attention.tend(session)
        last = shown(session)[-1]
        assert last == Video(SCREEN, 'image/jpeg', 'owner'), 'the exact original, not a re-encoding'
        assert attention.seen['owner'] and attention.owed == {}
        answered(attention)
        await attention.tend(session)
        assert len(shown(session)) == 3, 'nothing is owed any more'
    asyncio.run(scenario())


# -- 5. a line that holds the allowance ---------------------------------------------------------------
def held_line(now, mode):
    async def scenario():
        attention, session, _ = call(now, mode=mode)
        attention.uplink.allowance, attention.uplink.bound = WHOLE / 3, True
        await attention.deliver(session)
        answered(attention)
        return attention, session
    return scenario


def test_in_stream_a_held_line_resends_the_same_rendition_only_on_slots_of_1_2_4_8():
    now = [0.0]

    async def scenario():
        attention, session = await held_line(now, 'stream')()
        first = shown(session)[0]
        times = []
        for step in range(1, 50):
            now[0] = step * 0.5
            count = len(shown(session))
            await attention.tend(session)
            if len(shown(session)) > count:
                assert shown(session)[-1] == first, 'nothing larger fits: the same rendition is the measurement'
                times.append(now[0])
                answered(attention)
        # Counted from the delivery itself: the first re-send is a whole first slot later, never at once.
        gaps = [later - earlier for earlier, later in zip([0.0] + times, times)]
        assert gaps[:5] == [1.0, 2.0, 4.0, 8.0, 8.0], times
    asyncio.run(scenario())


def test_in_stream_a_held_line_waits_a_whole_first_slot_before_sending_the_same_picture_again():
    now = [0.0]

    async def scenario():
        attention, session = await held_line(now, 'stream')()
        now[0] = 0.5
        await attention.tend(session)
        assert len(shown(session)) == 1
    asyncio.run(scenario())


def test_in_turns_a_held_line_resends_only_with_a_turn_whose_slot_is_due():
    now = [0.0]

    async def scenario():
        attention, session = await held_line(now, 'turns')()
        for moment in (0.5, 1.0, 5.0, 30.0):
            now[0] = moment
            await attention.tend(session)
        assert len(shown(session)) == 1, 'turns: the clock never re-sends'
        await attention.deliver(session)  # a turn, its slot long due
        assert len(shown(session)) == 2 and shown(session)[-1] == shown(session)[0]
        answered(attention)
        now[0] += 1.5
        await attention.deliver(session)
        assert len(shown(session)) == 2, 'the next slot is two seconds away'
        now[0] += 0.5
        await attention.deliver(session)
        assert len(shown(session)) == 3
    asyncio.run(scenario())


# -- 6. a paused line ---------------------------------------------------------------------------------
def test_a_paused_line_sends_only_the_8_kib_probe_and_only_on_its_slots_whatever_the_payback():
    now = [0.0]

    async def scenario():
        attention, session, _ = call(now, mode='stream')
        attention.uplink.allowance, attention.uplink.bound = 4000.0, True
        await attention.deliver(session)
        (probe,) = shown(session)
        assert probe.data != SCREEN and price(probe.data, deflate=False) <= PROBE_BYTES
        answered(attention)
        attention.uplink.free_at = now[0] + 1000  # a payback the probe does not wait for
        times = [0.0]
        for step in range(1, 33):
            now[0] = step * 0.5
            count = len(shown(session))
            await attention.tend(session)
            if len(shown(session)) > count:
                assert price(shown(session)[-1].data, deflate=False) <= PROBE_BYTES
                times.append(now[0])
                answered(attention)
        assert [later - earlier for earlier, later in zip(times, times[1:])] == [1.0, 2.0, 4.0, 8.0]
    asyncio.run(scenario())


# -- 7. what replaces or ends a debt ------------------------------------------------------------------
def test_a_newer_frame_replaces_the_owed_picture_and_goes_at_once_with_its_slots_started_over():
    now = [0.0]

    async def scenario():
        attention, session = await held_line(now, 'stream')()
        line = attention.uplink
        while line.slot < 3:  # the old picture is several slots into its retries
            now[0] += 0.5
            count = len(shown(session))
            await attention.tend(session)
            if len(shown(session)) > count:
                answered(attention)
        assert line.retry_at > now[0]
        newer = picture(2)
        await attention.framed(SimpleNamespace(peer_id='owner', data=newer, mime='image/jpeg'), session)
        assert attention.owed['owner'].frame.data == newer
        sent = shown(session)[-1]
        assert sent.data != shown(session)[0].data and sent.data != SCREEN
        assert line.retry_at == now[0] + 1.0, 'the slots start over with it: a whole first slot from this send'
    asyncio.run(scenario())


def test_forget_drops_the_debt_and_refit_owes_every_picture_again_but_a_looks_original():
    async def scenario():
        attention, session, _ = call([0.0])
        attention.uplink.allowance = WHOLE / 3
        await attention.deliver(session)
        attention.forget('owner')
        assert attention.owed == {} and attention.frames == {}
        attention.seen.update(owner='a', camera='b')
        attention.owed['camera'] = module.Owed(Video(SCREEN, 'image/jpeg', 'camera'), 'b')
        image = [{'type': 'text', 'text': 'look'}, {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,AA=='}}]
        attention.refit([
            {'role': 'user', '_call_frame_source': 'owner', '_call_frame_digest': 'o', 'content': image},
            {'role': 'user', '_call_frame_source': 'camera', '_call_frame_digest': 'c', '_call_frame_original': True,
             'content': image},
            {'role': 'user', '_call_frame_source': 'window', '_call_frame_digest': 'w', '_call_frame_original': False,
             'content': image},
        ])
        assert attention.seen == {'owner': 'o', 'camera': 'c'} and attention.owed == {}
    asyncio.run(scenario())


# -- 8. what is told ----------------------------------------------------------------------------------
def test_a_reduced_picture_is_told_once_a_pause_once_and_the_original_once():
    now = [0.0]

    async def scenario():
        attention, session, told = call(now)
        attention.uplink.allowance, attention.uplink.bound = WHOLE / 3, True
        await attention.deliver(session)
        reduced = pixels(shown(session)[0].data)
        assert await attention.tend(session) == [], 'not while its fence is out'
        answered(attention)
        (fact,) = await attention.tend(session)
        assert '512×384' in fact and f'{reduced[0]}×{reduced[1]}' in fact
        assert told == [('reduced', 'screen')]
        assert await attention.tend(session) == [] and await attention.tend(session) == []
        assert told == [('reduced', 'screen')]
        attention.uplink.allowance = 4000.0
        (fact,) = await attention.tend(session)
        assert 'paused' in fact and told[-1] == ('paused', 'screen')
        assert await attention.tend(session) == []
        attention.uplink.allowance, attention.uplink.bound = WHOLE * 2, False
        notes = await attention.tend(session)
        assert shown(session)[-1] == Video(SCREEN, 'image/jpeg', 'owner')
        assert notes == ['The upload carries shared pictures at full size again.']
        assert told == [('reduced', 'screen'), ('paused', 'screen'), ('ok', 'screen')]
        answered(attention)
        assert await attention.tend(session) == []
    asyncio.run(scenario())


def test_a_full_size_picture_at_lower_quality_is_not_news():
    async def scenario():
        attention, session, told = call([0.0])
        attention.uplink.allowance, attention.uplink.bound = WHOLE - 1, True
        await attention.deliver(session)
        (sent,) = shown(session)
        assert sent.data != SCREEN and pixels(sent.data) == pixels(SCREEN)
        answered(attention)
        assert await attention.tend(session) == [] and told == []
    asyncio.run(scenario())


def test_a_share_that_ends_takes_its_notice_with_it_and_tells_the_voice_nothing():
    async def scenario():
        attention, session, told = call([0.0])
        attention.uplink.allowance, attention.uplink.bound = WHOLE / 3, True
        await attention.deliver(session)
        answered(attention)
        assert len(await attention.tend(session)) == 1
        attention.forget('owner')
        assert told == [('reduced', 'screen'), ('ok', 'screen')]
        assert await attention.tend(session) == []
    asyncio.run(scenario())


def test_an_original_delivered_by_a_look_clears_a_reduced_notice():
    async def scenario():
        attention, session, told = call([0.0])
        attention.uplink.allowance, attention.uplink.bound = WHOLE / 3, True
        await attention.deliver(session)
        answered(attention)
        await attention.tend(session)
        attention.uplink.allowance, attention.uplink.bound = WHOLE * 2, False
        await attention.attend(LOOK)
        (row,) = attention.looks['']
        assert row['_call_frame_original'] is True
        notes = await attention.tend(session)
        assert notes == ['The upload carries shared pictures at full size again.']
        assert told[-1] == ('ok', 'screen')
    asyncio.run(scenario())


# -- 9. the look --------------------------------------------------------------------------------------
def look_rows(attention):
    return attention.looks.pop('')


def image_of(row):
    url = next(part for part in row['content'] if part['type'] == 'image_url')['image_url']['url']
    return base64.b64decode(url.split(';base64,', 1)[1])


def test_a_look_on_an_unlimited_line_attaches_the_original():
    async def scenario():
        attention, session, _ = call([0.0])
        result = json.loads(await attention.attend(LOOK))
        (row,) = look_rows(attention)
        assert image_of(row) == SCREEN and row['_call_frame_original'] is True
        assert 'pixels' not in result['frames'][0]
        assert attention.seen['owner'] and attention.owed == {}
        assert session.sent == [], 'the write follows with the tool result'
    asyncio.run(scenario())


def test_a_look_on_a_limited_line_attaches_a_reduction_and_says_so():
    async def scenario():
        attention, _, _ = call([0.0])
        attention.uplink.allowance = WHOLE / 3
        result = json.loads(await attention.attend(LOOK))
        (row,) = look_rows(attention)
        reduced = pixels(image_of(row))
        assert image_of(row) != SCREEN and row['_call_frame_original'] is False
        assert price(image_of(row), deflate=False) <= WHOLE / 3
        named = f'reduced to {reduced[0]}×{reduced[1]} of 512×384'
        assert named in row['content'][0]['text']
        assert named in result['frames'][0]['pixels']
        assert 'owner' not in attention.seen and 'owner' in attention.owed
    asyncio.run(scenario())


@pytest.mark.parametrize('blocked', ['fence-outstanding', 'paused-between-slots'])
def test_a_look_that_cannot_go_now_attaches_no_pixels_and_says_why(blocked):
    now = [10.0]

    async def scenario():
        attention, _, _ = call(now)
        if blocked == 'fence-outstanding':
            attention.uplink.launched()
        else:
            attention.uplink.allowance, attention.uplink.retry_at = 4000.0, now[0] + 5
        result = json.loads(await attention.attend(LOOK))
        assert look_rows(attention) == []
        assert result['frames'][0]['pixels'] == SLOW_LOOK
        assert 'owner' not in attention.seen
    asyncio.run(scenario())


def test_the_sources_of_one_look_share_one_allowance():
    async def scenario():
        attention, _, _ = call([0.0])
        attention.frame(SimpleNamespace(peer_id='camera', data=picture(3), mime='image/jpeg'))
        attention.uplink.allowance = WHOLE * 0.9
        await attention.attend(LOOK)
        rows = look_rows(attention)
        assert len(rows) == 2
        assert sum(price(image_of(row), deflate=False) for row in rows) <= WHOLE * 0.9
    asyncio.run(scenario())


# -- 10. the seeing adapters keep the flag on their picture paths -------------------------------------
class Line:
    def __init__(self):
        self.calls = []

    def launched(self): self.calls.append(('launched',))
    def sampled(self, *values): self.calls.append(('sampled', *values))
    def opened(self, *values): self.calls.append(('opened', *values))
    def lost(self): self.calls.append(('lost',))
    def heard(self, *values): self.calls.append(('heard', *values))


class Transport:
    def __init__(self):
        self.written = 0

    def write(self, data):
        self.written += len(data)


def fencing(wire_class):
    """The tests' own provider wire with what a websocket also has: a transport and pings answered at once."""
    class Fenced(wire_class):
        def __init__(self, *args):
            super().__init__(*args)
            self.transport, self.lengths = Transport(), []

        async def ping(self):
            pong = asyncio.get_running_loop().create_future()
            pong.set_result(0.05)
            return pong

        async def send(self, raw):
            self.transport.write(raw.encode())
            self.lengths.append(len(raw.encode()))
            await super().send(raw)
    return Fenced


async def settle():
    for _ in range(5):
        await asyncio.sleep(0)


def look_row(data):
    return {'role': 'user', '_call_frame_source': 'owner', '_call_frame_digest': 'd', '_call_frame_original': False,
            'content': [{'type': 'text', 'text': '[attend result; peer owner]'},
                        {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,'
                                                            + base64.b64encode(data).decode()}}]}


def test_gemini_writes_reduced_pictures_and_look_rows_as_fenced_pictures_and_reports_audio(gemini):
    async def scenario():
        wire, line = fencing(GeminiWire)(), Line()
        session = gemini.GeminiSession(gemini_selected(), LiveOptions(), connect=wire.connect,
                                       observe=lambda *_: None)
        session.line = line
        try:
            await session.open()
            await session.receive()
            assert session.fences
            await settle()  # the opening's pongs were answered at once; their report runs on the loop
            assert [call[0] for call in line.calls] == ['opened']
            await session.send(Video(b'reduced', 'image/jpeg', 'owner'))
            await session.send(ToolOutputs((look_row(b'looked'),), session.tools))
            assert [call[0] for call in line.calls].count('launched') == 2
            await session.send(Audio(b'\x00\x00' * 1600, 16000))
            assert [call for call in line.calls if call[0] == 'heard'] == [('heard', wire.lengths[-1], pytest.approx(0.1))]
        finally:
            await session.close()
    asyncio.run(scenario())


def test_openai_writes_reduced_pictures_and_look_rows_as_fenced_pictures_and_reports_audio(providers):
    async def scenario():
        wire, line = fencing(OpenAIWire)('openai'), Line()
        adapter, _ = make(providers, 'openai', wire=wire)
        adapter.line = line
        try:
            await adapter.open()
            await adapter.receive()
            assert adapter.fences
            await settle()  # the opening's pongs were answered at once; their report runs on the loop
            assert [call[0] for call in line.calls] == ['opened']
            await adapter.send(Video(b'reduced', 'image/jpeg', 'owner'))
            while not wire.events.empty():
                await adapter.receive()
            await adapter.send(ToolOutputs((look_row(b'looked'),), adapter.tools))
            assert [call[0] for call in line.calls].count('launched') == 2
            await adapter.send(Audio(b'\x00\x00' * 2400, 24000))
            assert [call for call in line.calls if call[0] == 'heard'] == [('heard', wire.lengths[-1], pytest.approx(0.1))]
        finally:
            await adapter.close()
    asyncio.run(scenario())
