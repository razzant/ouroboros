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

from ouroboros.contracts.live_conversation import Audio, ContextUpdate, LiveOptions, ToolOutputs, Video
from ouroboros.contracts.realtime import canonical_json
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
    line.proven = True  # a picture's own fence reported: the line showed what it does with one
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


def test_a_still_screen_that_pauses_after_a_retry_keeps_its_slots():
    now = [0.0]

    async def scenario():
        attention, session = await held_line(now, 'stream')()
        now[0] = 1.0
        await attention.tend(session)
        assert len(shown(session)) == 2
        answered(attention, allowance=0, bound=True)
        # One reduced retry already went at 1s. The probes are due two and four seconds later.
        for at, count in ((2.5, 2), (3, 3), (6.5, 3), (7, 4)):
            now[0] = at
            await attention.tend(session)
            assert len(shown(session)) == count
            if attention.uplink.flying:
                assert price(shown(session)[-1].data, deflate=False) <= PROBE_BYTES
                answered(attention)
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


def test_a_changing_screen_is_told_reduced_by_what_the_voice_holds_not_by_the_newest_capture():
    """A stream replaces the debt with every capture: when the report of the picture that went comes back, the
    debt can already be a capture nothing of which has gone. The news is what the voice holds of the source."""
    now = [0.0]

    async def scenario():
        attention, session, told = call(now, mode='stream')
        attention.uplink.allowance, attention.uplink.bound = WHOLE / 3, True
        await attention.deliver(session)
        reduced = pixels(shown(session)[0].data)
        await attention.framed(SimpleNamespace(peer_id='owner', data=picture(2), mime='image/jpeg'), session)
        assert len(shown(session)) == 1 and attention.owed['owner'].price == 0, 'the newer capture waits its turn'
        answered(attention)
        attention.uplink.free_at = now[0] + 5  # speech is still catching up: the newer capture does not go yet
        (fact,) = await attention.tend(session)
        assert len(shown(session)) == 1
        assert f'reduced to {reduced[0]}×{reduced[1]}' in fact and told == [('reduced', 'screen')]
        assert await attention.tend(session) == [] and told == [('reduced', 'screen')]
    asyncio.run(scenario())


def test_a_pause_ends_with_the_first_full_size_picture_but_not_with_a_full_size_probe():
    now = [0.0]
    small = picture(3, size=(128, 96))  # full size at lower quality fits the probe; its own bytes do not

    async def paused(frame, mode='turns'):
        attention, session, told = call(now, mode=mode)
        attention.frame(SimpleNamespace(peer_id='owner', data=frame, mime='image/jpeg'))
        attention.uplink.allowance, attention.uplink.bound = 4000.0, True
        await attention.deliver(session)
        answered(attention)
        (fact,) = await attention.tend(session)
        assert 'paused' in fact and told == [('paused', 'screen')]
        return attention, session, told

    async def scenario():
        # The line carries pictures again, short of the exact one: full size at lower quality ends the pause.
        attention, session, told = await paused(SCREEN)
        attention.uplink.allowance, attention.uplink.bound = WHOLE - 1, False
        notes = await attention.tend(session)
        sent = shown(session)[-1]
        assert sent.data != SCREEN and pixels(sent.data) == pixels(SCREEN) and 'owner' in attention.owed
        assert notes == ['The upload carries shared pictures at full size again.']
        assert told == [('paused', 'screen'), ('ok', 'screen')]
        # A line still paused: its probe of a small picture is full size too, and the pause stands.
        assert price(small, deflate=False) > PROBE_BYTES
        attention, session, told = await paused(small, 'stream')
        (probe,) = shown(session)
        assert probe.data != small and pixels(probe.data) == pixels(small)
        now[0] += 1.0
        assert await attention.tend(session) == [] and len(shown(session)) == 2, 'the next probe, on its slot'
        answered(attention)
        assert await attention.tend(session) == [] and told == [('paused', 'screen')]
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
            # A context row carries a picture on the lanes that have no tool result to carry it (an earlier
            # conversation's batch, a screenshot): it holds the line like any picture. Words alone do not.
            await session.send(ContextUpdate(({'role': 'user', 'content': 'words only'},), respond=False))
            assert 'launched' not in [call[0] for call in line.calls]
            await session.send(ContextUpdate((look_row(b'offered'),), respond=False))
            assert [call[0] for call in line.calls].count('launched') == 1
            await session.send(Video(b'reduced', 'image/jpeg', 'owner'))
            await session.send(ToolOutputs((look_row(b'looked'),), session.tools))
            assert [call[0] for call in line.calls].count('launched') == 3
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


# -- review fixes (2026-12-03) ------------------------------------------------------------------------
def second_source(attention, peer='camera', seed=3, kind='camera'):
    attention.frame(SimpleNamespace(peer_id=peer, data=picture(seed), mime='image/jpeg'))
    attention.kinds[peer] = kind


def test_in_turns_a_different_capture_drops_the_owed_picture():
    async def scenario():
        attention, session, _ = call([0.0])
        attention.uplink.allowance = WHOLE / 3
        await attention.deliver(session)
        answered(attention)
        attention.frame(SimpleNamespace(peer_id='owner', data=SCREEN, mime='image/jpeg'))
        assert 'owner' in attention.owed, 'the same capture again keeps its debt'
        attention.frame(SimpleNamespace(peer_id='owner', data=picture(2), mime='image/jpeg'))
        assert 'owner' not in attention.owed, 'the next turn or look takes the new capture'
    asyncio.run(scenario())


def test_in_turns_a_picture_that_could_not_go_at_its_turn_gives_way_to_the_newer_capture_and_still_goes():
    """The default mode under a screen that changes every second: the turn's picture waited for speech to catch
    up, the next capture arrived first, and the turn used to get no picture at all."""
    now = [0.0]

    async def scenario():
        attention, session, _ = call(now)
        attention.uplink.allowance, attention.uplink.bound = WHOLE / 3, True
        attention.uplink.free_at = 3.0                 # speech is still catching up behind an earlier picture
        await attention.deliver(session)               # the turn: nothing can go yet
        assert session.sent == [] and attention.owed['owner'].price == 0
        newer = picture(2)
        attention.frame(SimpleNamespace(peer_id='owner', data=newer, mime='image/jpeg'))
        assert attention.owed['owner'].frame.data == newer and attention.owed['owner'].price == 0
        now[0] = 3.5
        await attention.tend(session)
        assert len(shown(session)) == 1 and attention.owed['owner'].frame.data == newer
        assert attention.owed['owner'].price > 0, 'a rendition of the newer capture went'
        # Once something of it has gone it is the turn's picture: a later capture is the next turn's.
        attention.frame(SimpleNamespace(peer_id='owner', data=picture(3), mime='image/jpeg'))
        assert 'owner' not in attention.owed
    asyncio.run(scenario())


def test_in_turns_a_pause_is_told_even_when_the_next_capture_dropped_the_probes_debt():
    now = [0.0]

    async def scenario():
        attention, session, told = call(now)
        attention.uplink.allowance, attention.uplink.bound = 4000.0, True
        await attention.deliver(session)               # the turn's probe goes; its fence is out
        assert len(shown(session)) == 1
        attention.frame(SimpleNamespace(peer_id='owner', data=picture(2), mime='image/jpeg'))
        assert 'owner' not in attention.owed
        answered(attention)
        (fact,) = await attention.tend(session)
        assert 'paused' in fact and told == [('paused', 'screen')]
    asyncio.run(scenario())


def test_back_at_an_earlier_capture_the_voice_gets_it_again_after_a_reduction_and_nothing_stale_before_one():
    """The provider keeps one picture of a source. A reduction of B replaced the exact A it held, so A is a new
    picture when the page shows it again; and a B nothing of which went is dropped once the page is back at the
    A the voice still holds."""
    now = [0.0]
    other = picture(2)

    def capture(data):
        return SimpleNamespace(peer_id='owner', data=data, mime='image/jpeg')

    async def scenario():
        attention, session, _ = call(now, mode='stream')
        await attention.deliver(session)                       # A, exact, on a line that shows no limit
        answered(attention, allowance=WHOLE / 3, bound=True)   # then the line limits
        await attention.framed(capture(other), session)
        assert len(shown(session)) == 2 and shown(session)[-1].data != other   # B, reduced
        answered(attention)
        now[0] += 10
        await attention.framed(capture(SCREEN), session)
        assert len(shown(session)) == 3 and attention.owed['owner'].frame.data == SCREEN, 'A is news again'

        attention, session, _ = call(now, mode='stream')
        await attention.deliver(session)                       # A, exact
        answered(attention, allowance=WHOLE / 3, bound=True)
        attention.uplink.free_at = now[0] + 5                  # speech is catching up: B cannot go yet
        await attention.framed(capture(other), session)
        assert len(shown(session)) == 1 and attention.owed['owner'].frame.data == other
        await attention.framed(capture(SCREEN), session)
        assert attention.owed == {}, 'the page is back at what the voice holds: nothing is owed'
        now[0] += 10
        await attention.tend(session)
        assert len(shown(session)) == 1
    asyncio.run(scenario())


def test_on_a_line_that_showed_no_limit_one_moments_pictures_go_together_and_the_next_capture_waits():
    """Two sharing peers at one boundary are one moment. The next capture is another: its fence may be the first
    to show that the line has dropped since, so it waits for every fence that is out."""
    now = [0.0]

    def capture(peer, seed):
        return SimpleNamespace(peer_id=peer, data=picture(seed), mime='image/jpeg')

    async def scenario():
        attention, session, _ = call(now, mode='stream')
        second_source(attention)
        await attention.deliver(session)
        assert [video.source for video in shown(session)] == ['owner'], 'before any report: one picture at a time'
        answered(attention)                                # it crossed and showed no limit
        await attention.tend(session)
        assert [video.source for video in shown(session)] == ['owner', 'camera']
        answered(attention)
        attention.frame(capture('owner', 5))               # both screens change in one moment
        attention.frame(capture('camera', 6))
        await attention.deliver(session)
        assert len(shown(session)) == 4 and attention.uplink.flying == 2, 'two sharing peers: together, as before'
        await attention.framed(capture('owner', 7), session)
        await attention.tend(session)
        assert len(shown(session)) == 4, 'a later capture waits: the line may have dropped since'
        answered(attention)
        answered(attention)
        await attention.tend(session)
        assert shown(session)[-1].data == picture(7)
    asyncio.run(scenario())


def test_at_a_turn_on_a_paused_line_the_probe_goes_to_each_owed_source_in_turn():
    now = [0.0]

    async def scenario():
        attention, session, _ = call(now)
        second_source(attention)
        attention.uplink.allowance, attention.uplink.bound = WHOLE / 3, True
        await attention.deliver(session)               # the screen, reduced; the camera waits behind its fence
        answered(attention)
        await attention.deliver(session)               # the camera, reduced
        answered(attention)
        attention.uplink.allowance = 1200.0            # the line pauses: one probe per turn
        served = []
        for _ in range(4):
            now[0] += 10
            count = len(shown(session))
            await attention.deliver(session)
            (probe,) = shown(session)[count:]
            served.append(probe.source)
            answered(attention)
        assert served == ['owner', 'camera', 'owner', 'camera']
    asyncio.run(scenario())


async def two_told(now):
    attention, session, told = call(now)
    second_source(attention)
    attention.uplink.allowance, attention.uplink.bound = WHOLE / 3, True
    await attention.deliver(session)   # the screen goes; the camera waits behind its fence
    answered(attention)
    await attention.deliver(session)   # the camera goes; the screen's re-send waits for its slot
    answered(attention)
    assert len(shown(session)) == 2
    assert len(await attention.tend(session)) == 2 and set(attention.told) == {'owner', 'camera'}
    return attention, session, told


def test_the_call_window_keeps_another_sources_notice_when_one_share_ends():
    async def scenario():
        attention, _, told = await two_told([0.0])
        attention.forget('owner')
        assert told[-1] == ('reduced', 'camera'), 'the camera is still reduced'
        attention.forget('camera')
        assert told[-1] == ('ok', 'camera')
    asyncio.run(scenario())


def test_one_original_of_two_keeps_the_others_notice_and_tells_the_voice_nothing_yet():
    async def scenario():
        attention, session, told = await two_told([0.0])
        attention.uplink.allowance, attention.uplink.bound = WHOLE * 4, False
        assert await attention.tend(session) == []
        (gone,) = [source for source in ('owner', 'camera') if source in attention.seen]
        (left,) = attention.told
        assert gone != left and told[-1] == ('reduced', attention.kinds[left])
    asyncio.run(scenario())


def test_a_frame_that_cannot_be_decoded_on_a_limited_line_is_dropped_quietly():
    async def scenario():
        attention, session, _ = call([0.0])
        attention.frame(SimpleNamespace(peer_id='owner', data=b'not an image', mime='image/jpeg'))
        attention.uplink.allowance = 10_000.0
        await attention.deliver(session)
        assert session.sent == [] and attention.owed == {}
        assert await attention.tend(session) == []
    asyncio.run(scenario())


def test_in_asked_a_requested_offers_picture_goes_when_the_line_clears_and_a_held_one_is_not_sent_again():
    """A view the mind asked to be offered (`revisit_after_s`) that met a busy line used to be lost for good:
    its offer went out without pixels and the clock never sent them."""
    now = [0.0]

    async def scenario():
        attention, session, _ = call(now, mode='asked')
        attention.uplink.allowance, attention.uplink.bound = WHOLE / 3, True
        attention.uplink.launched()                    # another picture's fence is out at the offer
        await attention.deliver(session, requested=True)
        assert session.sent == [] and attention.owed['owner'].price == 0
        answered(attention)
        await attention.tend(session)
        (late,) = shown(session)                       # as soon as the line can carry it
        assert late.data != SCREEN
        answered(attention)
        now[0] += 100
        await attention.tend(session)
        assert len(shown(session)) == 1, 'held: the clock does not send it again'
        attention.uplink.allowance, attention.uplink.bound = WHOLE * 0.8, False
        await attention.tend(session)
        assert len(shown(session)) == 2
        assert price(shown(session)[-1].data, deflate=False) > price(late.data, deflate=False), 'only a climb'
    asyncio.run(scenario())


def test_two_still_sources_on_a_paused_stream_take_turns_at_the_probe():
    now = [0.0]

    async def scenario():
        attention, session, _ = call(now, mode='stream')
        second_source(attention)
        attention.uplink.allowance, attention.uplink.bound = 4000.0, True
        await attention.deliver(session)
        answered(attention)
        for _ in range(12):
            now[0] += 8
            count = len(shown(session))
            await attention.tend(session)
            if len(shown(session)) > count:
                answered(attention)
        # The camera's debt began behind the screen's first probe; from there on the slots alternate.
        order = [command.source for command in shown(session)]
        assert len(order) >= 7 and order[1:7] == ['owner', 'camera'] * 3, order
    asyncio.run(scenario())


def test_a_fence_that_opened_during_the_encode_keeps_the_picture_back(monkeypatch):
    async def scenario():
        attention, session, _ = call([0.0])
        attention.uplink.allowance = WHOLE / 3
        real = module.fit

        def fit_while_another_write_starts(*args, **kwargs):
            attention.uplink.launched()
            return real(*args, **kwargs)

        monkeypatch.setattr(module, 'fit', fit_while_another_write_starts)
        await attention.deliver(session)
        assert session.sent == [] and attention.owed['owner'].price == 0
        assert attention.uplink.retry_at == 0 and attention.uplink.slot == 0, 'no slot was taken'
    asyncio.run(scenario())


def test_a_debt_replaced_during_the_encode_consumes_no_slot(monkeypatch):
    async def scenario():
        attention, session, _ = call([0.0])
        attention.uplink.allowance = WHOLE / 3
        real = module.fit

        def fit_while_a_new_capture_arrives(*args, **kwargs):
            attention.owed['owner'] = module.Owed(Video(picture(2), 'image/jpeg', 'owner'), 'newer')
            return real(*args, **kwargs)

        monkeypatch.setattr(module, 'fit', fit_while_a_new_capture_arrives)
        await attention.deliver(session)
        assert session.sent == [] and attention.owed['owner'].digest == 'newer'
        assert attention.uplink.retry_at == 0 and attention.uplink.slot == 0
    asyncio.run(scenario())


@pytest.mark.parametrize('held', [False, True], ids=['fresh', 'held-resend'])
def test_a_send_that_raises_consumes_no_slot(held):
    now = [0.0]

    async def scenario():
        attention, session, _ = call(now, mode='stream')
        if held:
            attention, session = await held_line(now, 'stream')()
            now[0] = 10.0
        else:
            attention.uplink.allowance = WHOLE / 3
        slot, retry = attention.uplink.slot, attention.uplink.retry_at

        async def refused(_command):
            raise ConnectionError('the socket closed')

        session.send = refused
        with pytest.raises(ConnectionError):
            await (attention.tend(session) if held else attention.deliver(session))
        assert (attention.uplink.slot, attention.uplink.retry_at) == (slot, retry)
        assert not attention.sending and 'owner' in attention.owed
    asyncio.run(scenario())


@pytest.mark.parametrize('change', ['stopped', 'restarted'])
def test_a_share_that_stopped_or_restarted_under_the_write_is_not_marked(change):
    async def scenario():
        attention, session, _ = call([0.0])
        newer = module.Owed(Video(picture(2), 'image/jpeg', 'owner'), 'newer')
        send = session.send

        async def meanwhile(command):
            await send(command)
            if change == 'stopped':
                attention.forget('owner')
            else:
                attention.owed['owner'] = newer

        session.send = meanwhile
        await attention.deliver(session)                # the original goes on an unlimited line
        assert 'owner' not in attention.seen
        assert attention.owed == ({} if change == 'stopped' else {'owner': newer}) and newer.price == 0
    asyncio.run(scenario())


def test_a_looks_claim_belongs_to_the_call_until_its_own_write_goes():
    async def scenario():
        attention, session, _ = call([0.0])
        await attention.attend(LOOK)
        assert len(look_rows(attention)) == 1 and attention.awaited == attention.uplink.launches
        attention.frame(SimpleNamespace(peer_id='owner', data=picture(2), mime='image/jpeg'))
        second = json.loads(await attention.attend(LOOK))   # a second look in the same tool batch
        assert look_rows(attention) == [] and second['frames'][0]['pixels'] == SLOW_LOOK
        second_source(attention, 'third', 5, 'screen')
        await attention.deliver(session)
        assert session.sent == [], 'nothing goes before the look\'s own write'
        attention.uplink.launched()                         # the look's pictures go with its tool result
        answered(attention)
        await attention.deliver(session)
        assert {command.source for command in shown(session)} == {'owner', 'third'}
        await attention.attend(LOOK)
        attention.refit([])
        assert attention.awaited is None
    asyncio.run(scenario())


def test_a_look_at_two_sources_saves_every_file_first_so_the_clock_sends_none_of_them_meanwhile():
    """While the second source's file was being saved, the driver's own pass sent the first source's picture: it
    went twice, and the second source's pixels were refused on a line that was clear."""
    now = [100.0]

    async def scenario():
        attention, session, _ = call(now, mode='asked')
        second_source(attention)
        attention.uplink.allowance, attention.uplink.bound = WHOLE * 0.9, False   # limited, its last sample rose

        async def retain(data, mime, *, source):
            await attention.tend(session)  # the peer loop goes on while a file is being saved
            return f'/frames/{source}.jpg'

        attention.host.retain_frame = retain
        result = json.loads(await attention.attend(LOOK))
        rows = look_rows(attention)
        assert shown(session) == [], 'nothing of the look went by the realtime path'
        assert [row['_call_frame_source'] for row in rows] == ['owner', 'camera']
        assert SLOW_LOOK not in str(result['frames'])
        await attention.tend(session)
        assert shown(session) == [], 'and nothing goes until the look\'s own pictures are written'
    asyncio.run(scenario())


def test_a_share_that_ends_while_a_looks_picture_is_made_leaves_no_debt_no_pixels_and_no_notice():
    async def scenario():
        attention, session, told = call([0.0])
        attention.uplink.allowance, attention.uplink.bound = WHOLE / 3, True
        made = attention.rendition

        async def then_stopped(owed, budget, session):
            shown = await made(owed, budget, session)
            attention.forget('owner')  # the owner stops sharing while the picture is being encoded
            return shown

        attention.rendition = then_stopped
        await attention.attend(LOOK)
        assert look_rows(attention) == [] and attention.owed == {} and attention.small == {}
        assert attention.awaited is None
        assert await attention.tend(session) == [] and told == [] and session.sent == []
    asyncio.run(scenario())


def test_a_still_picture_climbs_back_to_its_original_after_a_pause():
    """The fourth review's scenario: before the fix the measurements stuck at the probe's evidence, below the
    original, forever."""
    now = [0.0]
    large = picture(4, size=(1024, 768))
    whole = price(large, deflate=False)

    async def scenario():
        attention, session, _ = call(now, mode='stream')
        attention.frame(SimpleNamespace(peer_id='owner', data=large, mime='image/jpeg'))
        attention.uplink.allowance = whole * 0.6
        await attention.deliver(session)
        held = price(shown(session)[0].data, deflate=False)
        answered(attention, allowance=4000.0, bound=True)    # the line pauses
        prices = []
        for _ in range(16):
            now[0] += 10
            count = len(shown(session))
            await attention.tend(session)
            if len(shown(session)) == count:
                continue
            sent = shown(session)[-1]
            prices.append(price(sent.data, deflate=False))
            if sent.data == large:
                break
            assert attention.owed['owner'].price >= held, 'what the voice holds is not lowered by a probe'
            held = attention.owed['owner'].price
            attention.uplink.sampled(prices[-1], 0.002, 0.16)  # the line is fast again: holds of 2 ms
        assert shown(session)[-1].data == large and 'owner' in attention.seen, prices
        assert prices[0] <= PROBE_BYTES and len(prices) <= 10, prices
        assert all(later > earlier for earlier, later in zip(prices, prices[1:])), prices
    asyncio.run(scenario())


@pytest.mark.parametrize('refusal', ['fence-outstanding', 'paused-before-its-slot', 'earlier-look-unwritten'])
def test_a_refused_look_leaves_every_debt_as_it_was(refusal):
    now = [10.0]

    async def scenario():
        attention, session, _ = call(now)
        attention.uplink.allowance = WHOLE / 3
        await attention.deliver(session)
        answered(attention)
        debt = attention.owed['owner']
        second_source(attention)
        if refusal == 'fence-outstanding':
            attention.uplink.launched()
        elif refusal == 'paused-before-its-slot':
            attention.uplink.allowance, attention.uplink.retry_at = 4000.0, now[0] + 5
        else:
            attention.awaited = attention.uplink.launches
        result = json.loads(await attention.attend(LOOK))
        assert all(frame['pixels'] == SLOW_LOOK for frame in result['frames'])
        assert attention.owed == {'owner': debt} and debt.price and debt.frame.data == SCREEN
    asyncio.run(scenario())


def test_in_asked_a_refused_look_puts_nothing_on_the_clock():
    now = [0.0]

    async def scenario():
        attention, session, _ = call(now, mode='asked')
        attention.uplink.allowance, attention.uplink.bound = WHOLE / 3, True
        await attention.attend(LOOK)                     # look 1: a reduced f0
        assert look_rows(attention)[0]['_call_frame_original'] is False
        attention.uplink.launched()
        answered(attention)
        attention.uplink.free_at = now[0] + 5            # its payback
        attention.frame(SimpleNamespace(peer_id='owner', data=picture(2), mime='image/jpeg'))  # f1
        result = json.loads(await attention.attend(LOOK))  # look 2, refused
        assert result['frames'][0]['pixels'] == SLOW_LOOK
        now[0] += 60
        await attention.tend(session)
        assert session.sent == [], 'what a look could not attach waits for the mind to look again'
    asyncio.run(scenario())


def test_two_small_sources_on_a_paused_line_both_attach_in_one_look():
    now = [10.0]

    async def scenario():
        attention, _, _ = call(now)
        attention.frames.clear()
        for peer, seed in (('owner', 1), ('camera', 3)):
            attention.frame(SimpleNamespace(peer_id=peer, data=picture(seed, size=(64, 48)), mime='image/jpeg'))
        attention.uplink.allowance, attention.uplink.bound = 4000.0, True
        await attention.attend(LOOK)
        rows = look_rows(attention)
        assert len(rows) == 2 and sum(price(image_of(row), deflate=False) for row in rows) <= PROBE_BYTES
        assert attention.uplink.retry_at == now[0] + 1.0 and attention.uplink.slot == 1, 'one look, one slot'
    asyncio.run(scenario())


def test_a_refit_that_carries_a_sources_exact_picture_ends_its_notice():
    async def scenario():
        attention, session, told = call([0.0])
        attention.uplink.allowance, attention.uplink.bound = WHOLE / 3, True
        await attention.deliver(session)
        answered(attention)
        await attention.tend(session)
        assert attention.told == {'owner': 'reduced'}
        image = [{'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,AA=='}}]
        attention.refit([{'role': 'user', '_call_frame_source': 'owner', '_call_frame_digest': 'o', 'content': image}])
        assert attention.told == {} and told[-1] == ('ok', 'screen')
    asyncio.run(scenario())


def test_a_look_at_full_size_and_lower_quality_says_lower_detail_not_reduced():
    async def scenario():
        attention, _, _ = call([0.0])
        attention.uplink.allowance = WHOLE - 1
        result = json.loads(await attention.attend(LOOK))
        (row,) = look_rows(attention)
        assert pixels(image_of(row)) == pixels(SCREEN) and row['_call_frame_original'] is False
        assert 'at lower detail by a slow upload' in row['content'][0]['text']
        assert 'reduced to' not in row['content'][0]['text'] and 'reduced to' not in result['frames'][0]['pixels']
    asyncio.run(scenario())


@pytest.mark.parametrize('history', ['short', 'many-bytes-in-fewer-characters'])
def test_gemini_fences_the_largest_message_of_its_opening_by_its_bytes_not_always_the_setup(gemini, history):
    async def scenario():
        wire, line = fencing(GeminiWire)(), Line()
        session = gemini.GeminiSession(gemini_selected(), LiveOptions(), connect=wire.connect,
                                       observe=lambda *_: None)
        # A fresh fit's pictures ride a clientContent after the setup, and here outweigh it.
        pictures = {'clientContent': {'turns': [{'role': 'user', 'parts': [
            {'inlineData': {'mimeType': 'image/jpeg', 'data': base64.b64encode(SCREEN).decode()}}]}],
            'turnComplete': False}}
        session.events.append(pictures)
        if history != 'short':
            # A history in a script of three bytes a character: fewer characters than the pictures, more bytes.
            words = '語' * (len(canonical_json(pictures)) * 6 // 10)
            session.events[0]['setup']['systemInstruction']['parts'].append({'text': words})
            assert len(canonical_json(session.events[0])) < len(canonical_json(pictures))
        session.line = line
        try:
            await session.open()
            await settle()
            (opened,) = [call for call in line.calls if call[0] == 'opened']
            index = next(i for i, event in enumerate(wire.sent) if 'clientContent' in event)
            if history == 'short':
                assert opened[1] == wire.lengths[index] > wire.lengths[0], 'the pictures, not the setup'
            else:
                assert opened[1] == wire.lengths[0] > wire.lengths[index], 'the setup: the wire counts bytes'
            assert 'launched' not in [call[0] for call in line.calls], 'an opening is never a picture'
        finally:
            await session.close()
    asyncio.run(scenario())
