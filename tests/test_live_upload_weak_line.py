"""Voice first on a weak upload (razzant/ouroboros#2466), through the real call stack over a slow provider line.

Only the page and the provider are simulated (`tests._live_stack`); the line between the adapter and the provider
is `tests._live_upload_wire.LimitedTransport`, under the session's own byte counter. Pictures are a dense
text-like 1280x800 screen of about 300 KB; the microphone runs at the page's cadence throughout and carries noise,
so a compressing socket prices it as it prices speech. Each arm prints one `WEAK_LINE` line with its numbers.
"""
import asyncio
import base64
import io
import json
import random
import statistics
from functools import lru_cache

import pytest
from PIL import Image, ImageDraw

from ouroboros import realtime_session
from tests._extension_loader_shared import _clear_loader_state  # noqa: F401
from tests._live_stack import stack
from tests._live_stack_page import Page
from tests._live_stack_wire import NativeWire, ProviderServer
from tests._live_upload_wire import limit_connector, link_of
from tests._live_world import host_world as host_world

DELAY_S = 0.08        # each way: this Mac's good link showed a 0.13-0.21 s round trip to both services (2026-12-03)
FAST = 10_000_000     # a good link: nothing on it is slow
SLOW_FACT = 'Slow upload:'
RECOVERED_FACT = 'at full size again'
ENGINES = {'gemini': None, 'openai': 'deflate'}  # what each real service negotiates (measured 2026-12-03)


@lru_cache
def screen():
    """A seeded screen of small text, the page's own quality: not any operator's display."""
    chance = random.Random(2466)
    image = Image.new('RGB', (1280, 800), '#fbfbf8')
    draw = ImageDraw.Draw(image)
    letters = 'abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ 0123456789 .,;:()=+-'
    for row in range(4, 796, 16):
        x, end = 8 + chance.randrange(40), (chance.randrange(600, 1272) if chance.random() < .5 else 1272)
        while x < end:
            word = ''.join(chance.choice(letters) for _ in range(chance.randint(2, 10)))
            draw.text((x, row), word, fill=(chance.randrange(90),) * 3 if chance.random() < .8 else (30, 60, 170))
            x += 6 * len(word) + 6
    out = io.BytesIO()
    image.save(out, 'JPEG', quality=70)
    return out.getvalue()


def capture(number):
    """Every capture is a new picture: a JPEG comment changes its bytes, not its pixels."""
    original, comment = screen(), f'capture {number}'.encode()
    return original[:2] + b'\xff\xfe' + (len(comment) + 2).to_bytes(2, 'big') + comment + original[2:]


def picture_of(event):
    video = event.get('realtimeInput', {}).get('video')
    if video:
        return base64.b64decode(video['data'])
    for part in event.get('item', {}).get('content', []) if event.get('type') == 'conversation.item.create' else ():
        if part.get('type') == 'input_image' and part.get('image_url'):
            return base64.b64decode(part['image_url'].split(',', 1)[1])
    return None


class Bench:
    """What the provider receives, when, and how late the microphone reached it."""

    def __init__(self, monkeypatch, links):
        self.links, self.audio, self.pictures = links, [], []
        self.images, self.most_images = set(), 0   # OpenAI's picture items present in its conversation
        self.outputs = {}    # tool call id -> when its result reached the provider
        self.samples = []    # what each fenced write reported: (what, wire bytes, hold, round trip, allowance after)
        noise = random.Random(25)
        # Speech, not a constant: a deflating socket would shrink silence to nothing.
        monkeypatch.setattr(Page, 'microphone', lambda page: noise.randbytes(page.chunk * 2))
        native, bench = NativeWire.send, self

        async def observed(wire, raw):
            at = asyncio.get_running_loop().time()
            event = json.loads(raw)
            if event.get('type') == 'input_audio_buffer.append' or 'audio' in event.get('realtimeInput', {}):
                bench.audio.append(at)
                link = link_of(bench.links, wire.websocket)
                if link is not None:
                    link.audio_arrived(at)
            picture = picture_of(event)
            if picture is not None:
                bench.pictures.append((at, picture))
                if event.get('type') == 'conversation.item.create':
                    bench.images.add(event['item']['id'])
                    bench.most_images = max(bench.most_images, len(bench.images))
            if event.get('type') == 'conversation.item.delete':
                bench.images.discard(event['item_id'])
            for row in event.get('toolResponse', {}).get('functionResponses', ()):
                bench.outputs.setdefault(row['id'], at)
            if event.get('item', {}).get('type') == 'function_call_output':
                bench.outputs.setdefault(event['item']['call_id'], at)
            await native(wire, raw)

        monkeypatch.setattr(NativeWire, 'send', observed)
        fenced = realtime_session.JsonSession.fenced

        async def reported(session, payload, report, **kwargs):
            what = ('picture' if 'video' in payload.get('realtimeInput', {})
                    or payload.get('type') == 'conversation.item.create' else 'opening')

            def told(wire, hold, trip):
                report(wire, hold, trip)
                bench.samples.append((what, wire, hold and round(hold, 3), trip and round(trip, 3),
                                      round(getattr(session.line, 'allowance', 0))))
            return await fenced(session, payload, told, **kwargs)

        monkeypatch.setattr(realtime_session.JsonSession, 'fenced', reported)

    def lateness(self, start, end):
        return sorted((at, late) for link in self.links for at, late in link.lateness if start <= at < end)

    def gaps(self, start, end):
        times = [at for at in self.audio if start <= at <= end]
        return [b - a for a, b in zip(times, times[1:])]

    def received(self, start=0.0, end=float('inf')):
        return [data for at, data in self.pictures if start <= at < end]


def facts(run, text):
    return sum(text in str(row.get('content', '')) for row in run.host.messages)


def windows(run):
    return [v['status'] for v in run.page.controls if v.get('type') == 'video']


def thirds(rows, start, end):
    third = (end - start) / 3
    return ([late for at, late in rows if at < start + third], [late for at, late in rows if at >= end - third])


async def live(run, bench, *, mode):
    run.call.attention.mode = mode
    await run.wait(lambda: len(bench.audio) >= 50)  # a second of microphone over the line, before any picture
    loop = asyncio.get_running_loop()
    return statistics.median(late for _, late in bench.lateness(0, loop.time()))


async def capturing(run, start, seconds, *, every=1.0, first=0):
    loop = asyncio.get_running_loop()
    for step in range(int(seconds / every)):
        run.page.video(capture(first + step))
        await asyncio.sleep(max(0.0, start + (step + 1) * every - loop.time()))
    return first + int(seconds / every) - 1


async def weak_then_fast(host_world, monkeypatch, engine, rate, seconds, *, first_share_apart=False):
    """Share a changing screen on a slow line, then free the line and keep the screen still.

    `first_share_apart`: the decided residual (CONSENSUS_v4, Residuals) lets OpenAI's first share hold speech once
    when its compressed opening could not show the line. That stall is measured and printed; speech is judged after.
    """
    links = limit_connector(monkeypatch, rate, compression=ENGINES[engine], delay=DELAY_S)
    bench = Bench(monkeypatch, links)
    loop = asyncio.get_running_loop()
    async with stack(host_world, monkeypatch, engine) as run:
        baseline = await live(run, bench, mode='stream')
        uplink = run.call.attention.uplink
        opened = uplink.allowance
        run.page.share(True, 'screen')
        start = loop.time()
        last = await capturing(run, start, seconds)
        end = loop.time()
        assert not run.running.done(), run.page.closed
        pictures = bench.received(start, end)
        assert pictures, 'a shared screen must reach the provider'
        first_at = next(at for at, _ in bench.pictures if at >= start)
        first_original = pictures[0] in {capture(number) for number in range(last + 1)}
        stall = max(bench.gaps(start, first_at + 1.0), default=0.0)
        settled = first_at if first_share_apart else start
        gaps = bench.gaps(settled, end)
        rows = bench.lateness(settled, end)
        early, late = thirds(rows, settled, end)
        summary = dict(rate=rate, deflate=bool(ENGINES[engine]), source=len(screen()), opened_allowance=opened,
                       allowance=uplink.allowance, round_trip=round(run.call.session.round_trip, 3),
                       first_original=first_original, first_stall=round(stall, 3),
                       sizes=[len(p) for p in pictures], max_gap=round(max(gaps, default=0), 3),
                       baseline=round(baseline, 3),
                       late_first_third=[round(min(early, default=0), 3), round(statistics.median(early or [0]), 3),
                                         round(max(early, default=0), 3)],
                       late_last_third=[round(min(late, default=0), 3), round(statistics.median(late or [0]), 3),
                                        round(max(late, default=0), 3)],
                       slow_facts=facts(run, SLOW_FACT), window=windows(run), most_images=bench.most_images,
                       samples=list(bench.samples))
        print('WEAK_LINE', engine, 'weak', summary)
        assert gaps and max(gaps) < 1.0, summary
        assert all(len(p) < len(screen()) for p in pictures[1 if first_share_apart else 0:]), summary
        # Speech is late only behind a picture: between pictures it is back at its own baseline, and over the run
        # it does not drift later (CONSENSUS_v4 §6, payback).
        assert early and late and min(late) <= baseline + 0.1, summary
        assert statistics.median(late) <= max(statistics.median(early), baseline) + 0.15, summary
        assert facts(run, SLOW_FACT) == 1, summary
        assert {'reduced', 'paused'} & set(windows(run)), summary

        for link in links:
            link.rate = FAST
        freed = loop.time()
        # A still screen: no new capture. The exact original of the last one must follow by itself (§4, §7).
        await run.wait(lambda: capture(last) in bench.received(freed), timeout=60)
        await run.wait(lambda: facts(run, RECOVERED_FACT) == 1, timeout=30)
        await run.wait(lambda: windows(run)[-1:] == ['ok'], timeout=30)
        returned = loop.time() - freed
        after = bench.received(freed)
        print('WEAK_LINE', engine, 'freed', dict(seconds_to_original=round(returned, 2), sizes=[len(p) for p in after],
              slow_facts=facts(run, SLOW_FACT), recovered_facts=facts(run, RECOVERED_FACT), window=windows(run),
              allowance=uplink.allowance, most_images=bench.most_images, samples=bench.samples[len(summary['samples']):]))
        assert facts(run, SLOW_FACT) == 1
        if engine == 'openai':
            # The same source's picture replaces the one before it (delete, then create).
            assert bench.most_images == 1, bench.most_images
    assert run.result[1]['execution_status'] == 'ok', run.result


def test_gemini_at_fifty_kilobytes_keeps_speech_reduces_pictures_and_restores_a_still_screen(host_world, monkeypatch):
    asyncio.run(weak_then_fast(host_world, monkeypatch, 'gemini', 50_000, 24))


def test_openai_at_eighty_kilobytes_stalls_once_then_keeps_speech_and_restores_a_still_screen(host_world, monkeypatch):
    asyncio.run(weak_then_fast(host_world, monkeypatch, 'openai', 80_000, 24, first_share_apart=True))


@pytest.mark.parametrize('engine', ['gemini', 'openai'])
def test_a_good_link_delivers_every_picture_exactly_and_says_nothing(host_world, monkeypatch, engine):
    async def scenario():
        links = limit_connector(monkeypatch, FAST, compression=ENGINES[engine], delay=DELAY_S)
        bench = Bench(monkeypatch, links)
        loop = asyncio.get_running_loop()
        async with stack(host_world, monkeypatch, engine) as run:
            await live(run, bench, mode='stream')
            run.page.share(True, 'screen')
            start = loop.time()
            last = await capturing(run, start, 4)
            await run.wait(lambda: capture(last) in bench.received(start), timeout=30)
            await run.quiet()
            pictures = bench.received(start)
            gaps = bench.gaps(start, loop.time())
            print('WEAK_LINE', engine, 'good', dict(sizes=[len(p) for p in pictures], max_gap=round(max(gaps), 3),
                  allowance=run.call.attention.uplink.allowance, round_trip=round(run.call.session.round_trip, 3),
                  slow_facts=facts(run, SLOW_FACT), window=windows(run)))
            captures = {capture(number) for number in range(last + 1)}
            assert all(p in captures for p in pictures), [len(p) for p in pictures]
            assert facts(run, SLOW_FACT) == 0 and facts(run, RECOVERED_FACT) == 0
            assert set(windows(run)) <= {'ok'}
        assert run.result[1]['execution_status'] == 'ok', run.result
    asyncio.run(scenario())


def test_a_look_on_a_weak_line_is_answered_with_at_most_one_picture_within_the_allowance(host_world, monkeypatch):
    async def scenario():
        from skills.live_conversation.attention import SLOW_LOOK
        links = limit_connector(monkeypatch, 50_000, compression=None, delay=DELAY_S)
        bench = Bench(monkeypatch, links)
        loop = asyncio.get_running_loop()
        async with stack(host_world, monkeypatch, 'gemini') as run:
            await live(run, bench, mode='asked')
            uplink = run.call.attention.uplink
            run.page.share(True, 'screen')
            shared = loop.time()
            run.page.video(capture(0))
            await run.wait(lambda: any(f.data == capture(0) for f in run.call.attention.frames.values()))
            await run.wait(lambda: not run.call.pending_offers and run.call.quiet())
            attention, attempts = run.call.attention, []
            attempt = attention.attempt

            async def attempted(session, source, **kwargs):
                # Which of the attention's own paths wrote a picture, as evidence beside the provider's receipts.
                sent = await attempt(session, source, **kwargs)
                if sent:
                    attempts.append((round(loop.time() - shared, 3), attention.mode, kwargs))
                return sent

            attention.attempt = attempted
            looks = []
            for number, cid in enumerate(('look-weak-1', 'look-weak-2')):
                if number:
                    run.page.video(capture(1))
                    await run.wait(lambda: any(f.data == capture(1) for f in attention.frames.values()))
                allowance, start = uplink.allowance, loop.time()
                run.wire.tool(cid, 'attend', {'see': None, 'look': True, 'revisit_after_s': None})
                await run.wait(lambda: cid in run.wire.outputs)  # the call is answered, not stranded
                result = run.wire.outputs[cid]
                result = json.loads(result['output'] if isinstance(result, dict) else result)
                await run.quiet()
                answered = bench.outputs[cid]
                # The look's own pixels go before its result (Gemini writes them ahead of the tool response).
                looks.append(dict(allowance=round(allowance), pictures=bench.received(start, answered + 1e-6),
                                  answered=answered, pixels=[f.get('pixels') for f in result['frames']]))
            await asyncio.sleep(2)
            summary = dict(source=len(screen()), looks=[dict(look, pictures=[len(p) for p in look['pictures']],
                after=[len(p) for p in bench.received(look['answered'] + 1e-6)], answered=None) for look in looks],
                attempts=attempts, samples=bench.samples, max_gap=round(max(bench.gaps(shared, loop.time())), 3))
            print('WEAK_LINE', 'gemini', 'look', summary)
            for look in looks:
                assert len(look['pictures']) <= 1, summary
                for picture in look['pictures']:
                    assert len(picture) < len(screen()), summary
                    assert len(base64.b64encode(picture)) <= look['allowance'], summary
                if not look['pictures']:
                    assert SLOW_LOOK in look['pixels'], summary
            assert not run.running.done()
        assert run.result[1]['execution_status'] == 'ok', run.result
    asyncio.run(scenario())


def test_a_provider_that_never_answers_pings_keeps_speech_and_gets_no_second_picture(host_world, monkeypatch):
    async def scenario():
        from websockets.frames import Opcode
        native = ProviderServer.accept

        async def deaf(self, websocket):
            send_frame = websocket.protocol.send_frame
            websocket.protocol.send_frame = lambda frame: None if frame.opcode is Opcode.PONG else send_frame(frame)
            return await native(self, websocket)

        monkeypatch.setattr(ProviderServer, 'accept', deaf)
        links = limit_connector(monkeypatch, FAST, compression=None, delay=DELAY_S)
        bench = Bench(monkeypatch, links)
        loop = asyncio.get_running_loop()
        async with stack(host_world, monkeypatch, 'gemini') as run:
            await live(run, bench, mode='stream')
            run.page.share(True, 'screen')
            start = loop.time()
            await capturing(run, start, 6, every=0.5)
            await asyncio.sleep(1)
            pictures, gaps = bench.received(start), bench.gaps(start, loop.time())
            print('WEAK_LINE', 'gemini', 'deaf', dict(sizes=[len(p) for p in pictures], max_gap=round(max(gaps), 3),
                  flying=run.call.attention.uplink.flying, allowance=run.call.attention.uplink.allowance))
            assert max(gaps) < 1.0
            assert len(pictures) == 1, [len(p) for p in pictures]
            assert not run.running.done()
        assert run.result[1]['execution_status'] == 'ok', run.result  # the call ends when asked: nothing hangs
    asyncio.run(scenario())
