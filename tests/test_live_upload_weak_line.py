"""Voice first on a weak upload (razzant/ouroboros#2466), through the real call stack over a slow provider line.

Only the page and the provider are simulated (`tests._live_stack`); the line between the adapter and the provider
is `tests._live_upload_wire.LimitedTransport`, under the session's own byte counter. Pictures are a dense
text-like 1280x800 screen of about 300 KB; the microphone runs at the page's cadence throughout and carries noise,
so a compressing socket prices it as it prices speech. Each arm prints one `WEAK_LINE` line with its numbers.

Speech lateness is read twice: from the session's audio write to the provider's receipt (per socket, in order),
and from the moment the page hands a microphone chunk to the call to the provider's receipt of its last sample
(matched by sample count), which also counts time queued in the driver's loop or behind an encode.
"""
import asyncio
import base64
import bisect
import functools
import io
import json
import math
import random
import statistics
import sys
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
ENGINE_RATES = {'gemini': 16000, 'openai': 24000}  # the PCM each adapter sends; the page captures at 48 kHz
PROBE_BYTES = 8 * 1024
CONSTITUTION_CHARS = 12_000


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


@lru_cache
def dense():
    """1280x960 of saturated 8-pixel colour noise: its eighth-side rendition is pure noise, dearer than the probe."""
    chance = random.Random(8)
    pixels = bytes(255 if byte & 1 else 0 for byte in chance.randbytes(160 * 120 * 3))
    image = Image.frombytes('RGB', (160, 120), pixels).resize((1280, 960), Image.NEAREST)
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


def pcm_of(event):
    audio = event.get('audio') if event.get('type') == 'input_audio_buffer.append' else (
        event.get('realtimeInput', {}).get('audio', {}).get('data'))
    return base64.b64decode(audio) if audio else None


def amount(value):
    return value if value == math.inf else round(value)


class Bench:
    """What the provider receives, when, and how late the microphone reached it."""

    def __init__(self, monkeypatch, links, engine):
        self.links, self.audio, self.pictures = links, [], []
        self.images, self.most_images = set(), 0   # OpenAI's picture items present in its conversation
        self.outputs = {}    # tool call id -> when its result reached the provider
        self.samples = []    # what each fenced write reported: (what, wire bytes, hold, round trip, allowance after)
        self.captured, self.captured_at = [], []   # page samples handed to the call so far, and when
        self.carried, self.page_lateness = 0, []   # engine samples the provider received; (capture, seconds late)
        scale = 48000 / ENGINE_RATES[engine]
        noise = random.Random(25)
        # Speech, not a constant: a deflating socket would shrink silence to nothing.
        monkeypatch.setattr(Page, 'microphone', lambda page: noise.randbytes(page.chunk * 2))
        tick, bench = Page.tick, self
        self.due = 0.0  # when the microphone's next 20 ms chunk exists

        def ticked(page, *, capture=True):
            # A microphone is real time: one 20 ms chunk per 20 ms of the clock at most. The shared pump sleeps
            # 20 ms per chunk, and where timers fire early (asyncio on Windows runs one up to a 15.6 ms clock tick
            # ahead) it would speak faster than real time, more than a line sized to the microphone can carry.
            if capture:
                now = asyncio.get_running_loop().time()
                capture = now >= bench.due
                if capture:
                    bench.due = max(bench.due, now - 0.02) + 0.02
            tick(page, capture=capture)
            if capture:  # the chunk is in the call's hands now: what the owner said, as of this moment
                bench.captured.append((bench.captured[-1] if bench.captured else 0) + page.chunk)
                bench.captured_at.append(asyncio.get_running_loop().time())

        monkeypatch.setattr(Page, 'tick', ticked)
        native = NativeWire.send

        async def observed(wire, raw):
            at = asyncio.get_running_loop().time()
            event = json.loads(raw)
            pcm = pcm_of(event)
            if pcm is not None:
                bench.audio.append(at)
                link = link_of(bench.links, wire.websocket)
                if link is not None:
                    link.audio_arrived(at)
                bench.carried += len(pcm) // 2
                index = bisect.bisect_left(bench.captured, bench.carried * scale - 1)
                if index < len(bench.captured):
                    captured = bench.captured_at[index]
                    bench.page_lateness.append((captured, at - captured))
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
                try:  # the instrument must never raise inside the product's pong callback
                    bench.samples.append((what, wire, hold and round(hold, 3), trip and round(trip, 3),
                                          amount(getattr(session.line, 'allowance', 0))))
                except Exception as exc:  # noqa: BLE001 - kept as evidence instead
                    bench.samples.append((what, 'instrument failed', repr(exc)))
            return await fenced(session, payload, told, **kwargs)

        monkeypatch.setattr(realtime_session.JsonSession, 'fenced', reported)

    def lateness(self, start, end, *, page=False):
        rows = self.page_lateness if page else [row for link in self.links for row in link.lateness]
        return sorted((at, late) for at, late in rows if start <= at < end)

    def gaps(self, start, end):
        times = [at for at in self.audio if start <= at <= end]
        return [b - a for a, b in zip(times, times[1:])]

    def received(self, start=0.0, end=float('inf')):
        return [data for at, data in self.pictures if start <= at < end]


LINES = []  # the shaped links of the arm now running: their heartbeats say whether the machine stood still


def line(monkeypatch, rate, **kwargs):
    links = limit_connector(monkeypatch, rate, **kwargs)
    LINES.append(links)
    return links


def measured(arm):
    """A timing arm on a machine whose event loop stood still for a second or more measured the machine, or a
    product that blocks its own loop: its failure says so first, with how long the loop stood. It stays a
    failure; the stall is what to look at before the numbers."""
    @functools.wraps(arm)
    def run(*args, **kwargs):
        LINES.clear()
        try:
            return arm(*args, **kwargs)
        except (AssertionError, asyncio.TimeoutError) as error:
            stood = [held for links in LINES for link in links for _, held in link.stalls if held >= 1.0]
            if not stood:
                raise
            raise AssertionError(f'the event loop stood still for {stood[:6]} s during this measurement (a starved '
                                 f'machine, or a product that blocks its loop): {str(error)[:300]}') from error
    return run


def facts(run, text):
    return sum(text in str(row.get('content', '')) for row in run.host.messages)


def windows(run):
    return [v['status'] for v in run.page.controls if v.get('type') == 'video']


def thirds(rows, start, end):
    third = (end - start) / 3
    return ([late for at, late in rows if at < start + third], [late for at, late in rows if at >= end - third])


def stalls(links, start):
    """Where the call's own event loop stood still (host I/O, a loaded machine): speech and the line stop with it.
    A stall still under way is listed too, its length so far marked open."""
    rows = [(round(at - start, 2), held) for link in links for at, held in link.stalls if at >= start]
    for link in links:
        if link.loop.time() - link.beat > 0.25:
            rows.append((round(link.beat - start, 2), 'open', round(link.loop.time() - link.beat, 3)))
    return rows


def spread(values):
    return [round(min(values, default=0), 3), round(statistics.median(values or [0]), 3),
            round(max(values, default=0), 3)]


async def live(run, bench, *, mode):
    """Speech's own lateness on this line before any picture: the median of its last second, after the opening's
    own backlog (the page captures from the moment the call is live, while the setup may still be crossing)."""
    run.call.attention.mode = mode
    await run.wait(lambda: len(bench.audio) >= 50)
    loop = asyncio.get_running_loop()
    await asyncio.sleep(1)
    now = loop.time()
    rows, page_rows = bench.lateness(now - 1, now), bench.lateness(now - 1, now, page=True)
    assert rows and page_rows, ('no speech reached the provider in the last second before any picture',
                                stalls(bench.links, now - 5))
    return statistics.median(late for _, late in rows), statistics.median(late for _, late in page_rows)


async def capturing(run, start, seconds, *, every=1.0, first=0):
    loop = asyncio.get_running_loop()
    for step in range(int(seconds / every)):
        run.page.video(capture(first + step))
        await asyncio.sleep(max(0.0, start + (step + 1) * every - loop.time()))
    return first + int(seconds / every) - 1


async def weak_then_fast(host_world, monkeypatch, engine, rate, seconds, *, first_share='bounded'):
    """Share a changing screen on a slow line, then free the line and keep the screen still.

    `first_share` says what the opening let the first picture be (CONSENSUS_v4 §5 and Residuals):
    'bounded' when the opening showed the line, so every picture is judged; 'whole' when OpenAI's compressed opening
    could not tell the line from TCP's start, so the first share is the page's original and holds speech once. That
    stall is measured and printed; speech is judged after it. 'apart' only measures the first share.
    """
    links = line(monkeypatch, rate, compression=ENGINES[engine], delay=DELAY_S)
    bench = Bench(monkeypatch, links, engine)
    loop = asyncio.get_running_loop()
    async with stack(host_world, monkeypatch, engine) as run:
        baseline, page_baseline = await live(run, bench, mode='stream')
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
        settled = start if first_share == 'bounded' else first_at
        gaps = bench.gaps(settled, end)
        rows, page_rows = bench.lateness(settled, end), bench.lateness(settled, end, page=True)
        early, late = thirds(rows, settled, end)
        page_early, page_late = thirds(page_rows, settled, end)
        summary = dict(rate=rate, deflate=bool(ENGINES[engine]), source=len(screen()), opened_allowance=amount(opened),
                       allowance=amount(uplink.allowance), round_trip=round(run.call.session.round_trip, 3),
                       first_original=first_original, first_stall=round(stall, 3),
                       sizes=[len(p) for p in pictures], max_gap=round(max(gaps, default=0), 3),
                       baseline=round(baseline, 3), late_first_third=spread(early), late_last_third=spread(late),
                       page_baseline=round(page_baseline, 3), page_first_third=spread(page_early),
                       page_last_third=spread(page_late),
                       slow_facts=facts(run, SLOW_FACT), window=windows(run), most_images=bench.most_images,
                       samples=list(bench.samples),
                       speech=dict(captured=sum(start <= at < end for at in bench.captured_at),
                                   received=sum(start <= at < end for at in bench.audio),
                                   last_received=round(max(bench.audio) - start, 2),
                                   written=sum(start <= at < end for link in links for at in
                                               [row[0] for row in link.lateness] + list(link.audio_written)),
                                   last_written=round(max(at for link in links for at in
                                       [row[0] for row in link.lateness] + list(link.audio_written)) - start, 2),
                                   queued=[link.queued for link in links],
                                   loop_stalls=stalls(links, start),
                                   states=[v['state'] for v in run.page.controls if 'state' in v][-3:]))
        print('WEAK_LINE', engine, 'weak', summary)
        if first_share == 'whole':
            assert first_original, summary
        assert gaps and max(gaps) < 1.0, summary
        # The gaps end at the last chunk that arrived: what the page said in this interval must have arrived too,
        # all but the second a queue may hold (fifty 20 ms chunks).
        assert summary['speech']['captured'] - summary['speech']['received'] <= 50, summary
        assert all(len(p) < len(screen()) for p in pictures[0 if first_share == 'bounded' else 1:]), summary
        # Speech is late only behind a picture: between pictures it is back at its own baseline, and over the run
        # it does not drift later (CONSENSUS_v4 §6, payback). Both measures: the socket's and the page's.
        for base, first, final in ((baseline, early, late), (page_baseline, page_early, page_late)):
            assert first and final and min(final) <= base + 0.1, summary
            assert statistics.median(final) <= max(statistics.median(first), base) + 0.15, summary
        # Every change of the window's line is told once, and a steady line has one: whichever capture the report
        # found, however its samples wobble (31913 -> 32007 -> 32013 -> 32058 in one run is not a line that grew).
        # Where the event loop's clock ticks every 15.6 ms (Windows before Python 3.13) a hold reads 4 % either
        # way, and on a line this close to the microphone's need that can cross the pause threshold and back.
        changes = [status for status in windows(run) if status != 'ok']
        assert facts(run, SLOW_FACT) == len(changes) >= 1, summary
        assert len(changes) == 1 or sys.platform == 'win32', summary

        for link in links:
            link.rate = FAST
        freed = loop.time()
        # A still screen: no new capture. The exact original of the last one must follow by itself (§4, §7).
        await run.wait(lambda: capture(last) in bench.received(freed), timeout=60)
        await run.wait(lambda: windows(run)[-1:] == ['ok'], timeout=30)
        await run.wait(lambda: facts(run, RECOVERED_FACT) == windows(run).count('ok'), timeout=30)
        returned = loop.time() - freed
        after = bench.received(freed)
        print('WEAK_LINE', engine, 'freed', dict(seconds_to_original=round(returned, 2), sizes=[len(p) for p in after],
              slow_facts=facts(run, SLOW_FACT), recovered_facts=facts(run, RECOVERED_FACT), window=windows(run),
              allowance=amount(uplink.allowance), most_images=bench.most_images,
              samples=bench.samples[len(summary['samples']):]))
        whole = windows(run).count('ok')
        assert facts(run, SLOW_FACT) == len(windows(run)) - whole and facts(run, RECOVERED_FACT) == whole
        assert whole == 1 or sys.platform == 'win32', windows(run)
        if engine == 'openai':
            # The same source's picture replaces the one before it (delete, then create).
            assert bench.most_images == 1, bench.most_images
        assert not any('instrument failed' in sample for sample in bench.samples), bench.samples
    assert run.result[1]['execution_status'] == 'ok', run.result


@measured
def test_gemini_at_fifty_kilobytes_keeps_speech_reduces_pictures_and_restores_a_still_screen(host_world, monkeypatch):
    asyncio.run(weak_then_fast(host_world, monkeypatch, 'gemini', 50_000, 24))


@measured
def test_openai_at_eighty_kilobytes_whose_opening_shows_the_line_keeps_speech_and_restores(host_world, monkeypatch):
    # This harness's compressed opening (about 13.7 KB) is under TCP's initial window: it resolves the line.
    asyncio.run(weak_then_fast(host_world, monkeypatch, 'openai', 80_000, 24, first_share='apart'))


@measured
def test_openai_at_eighty_kilobytes_whose_opening_is_ambiguous_sends_one_original_then_keeps_speech(
        host_world, monkeypatch):
    # This test's own installation copy gets a constitution of nearly incompressible synthetic text: it lifts the
    # largest opening message (the first system block) from about 13.7 KB to about 23 KB on the wire. At 80 kB/s
    # and a 0.16 s round trip that hold is within what TCP's start explains, so the opening cannot show the line.
    chance = random.Random(4466)
    text = ''.join(chance.choice('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,;:-')
                   for _ in range(CONSTITUTION_CHARS))
    (host_world.env.repo_dir / 'BIBLE.md').write_text('# Synthetic constitution\n\n' + text + '\n', encoding='utf-8')
    asyncio.run(weak_then_fast(host_world, monkeypatch, 'openai', 80_000, 16, first_share='whole'))


@pytest.mark.parametrize('engine', ['gemini', 'openai'])
@measured
def test_a_good_link_delivers_every_picture_exactly_and_says_nothing(host_world, monkeypatch, engine):
    async def scenario():
        links = line(monkeypatch, FAST, compression=ENGINES[engine], delay=DELAY_S)
        bench = Bench(monkeypatch, links, engine)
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
                  loop_stalls=stalls(links, start),
                  allowance=amount(run.call.attention.uplink.allowance),
                  round_trip=round(run.call.session.round_trip, 3), slow_facts=facts(run, SLOW_FACT),
                  window=windows(run), samples=bench.samples))
            # Every capture, exact and in order: a good line drops none and reduces none. Where the loop itself
            # stood still, a capture can be overtaken by the next while the picture before it is unconfirmed (a
            # stream delivers the latest): what arrives is still exact, in order, and ends with the last.
            captures = [capture(number) for number in range(last + 1)]
            if stalls(links, start):
                assert pictures == [p for p in captures if p in pictures] and pictures[-1:] == captures[-1:], (
                    [len(p) for p in pictures])
            else:
                assert pictures == captures, [len(p) for p in pictures]
            assert facts(run, SLOW_FACT) == 0 and facts(run, RECOVERED_FACT) == 0
            assert set(windows(run)) <= {'ok'}
            assert not any('instrument failed' in sample for sample in bench.samples), bench.samples
        assert run.result[1]['execution_status'] == 'ok', run.result
    asyncio.run(scenario())


@measured
def test_a_look_on_a_weak_line_is_answered_with_at_most_one_picture_within_the_allowance(host_world, monkeypatch):
    async def scenario():
        from skills.live_conversation.attention import SLOW_LOOK
        links = line(monkeypatch, 50_000, compression=None, delay=DELAY_S)
        bench = Bench(monkeypatch, links, 'gemini')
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
                looks.append(dict(allowance=allowance, pictures=bench.received(start, answered + 1e-6),
                                  answered=answered, pixels=[f.get('pixels') for f in result['frames']]))
            await asyncio.sleep(2)
            for look in looks:
                look['after'] = [len(p) for p in bench.received(look['answered'] + 1e-6)]
            summary = dict(source=len(screen()), looks=[dict(look, allowance=amount(look['allowance']),
                pictures=[len(p) for p in look['pictures']], answered=None) for look in looks],
                attempts=attempts, samples=bench.samples, max_gap=round(max(bench.gaps(shared, loop.time())), 3),
                loop_stalls=stalls(links, shared))
            print('WEAK_LINE', 'gemini', 'look', summary)
            for look in looks:
                assert len(look['pictures']) <= 1, summary
                for picture in look['pictures']:
                    assert len(picture) < len(screen()), summary
                    assert len(base64.b64encode(picture)) <= look['allowance'], summary
                if not look['pictures']:
                    assert SLOW_LOOK in look['pixels'], summary
                # Nothing follows a look's result on its own: no timer re-send in `asked`.
                assert look['after'] == [], summary
            assert sum(len(look['pictures']) for look in looks) == 1, summary
            assert not run.running.done()
        assert run.result[1]['execution_status'] == 'ok', run.result
    asyncio.run(scenario())


def test_a_look_whose_picture_went_by_a_lane_that_does_not_fence_holds_no_later_look_back(host_world, monkeypatch):
    """A look's claim on the line ends when its own picture is written between pings. A lane that writes it
    plainly (an earlier conversation's batch told as a host fact, a fallback row) never does: the claim ends
    with the look's tool batch all the same, or no picture would go for the rest of the call."""
    async def scenario():
        from skills.live_conversation.attention import SLOW_LOOK
        async with stack(host_world, monkeypatch, 'gemini') as run:
            attention, session = run.call.attention, run.call.session
            attention.mode = 'asked'
            assert session.fences
            session.write_picture = lambda payload, *, snapshot=None: session.write(payload, snapshot=snapshot)
            run.page.share(True, 'screen')
            for number, cid in enumerate(('look-plain-1', 'look-plain-2')):
                run.page.video(capture(number))
                await run.wait(lambda: any(f.data == capture(number) for f in attention.frames.values()))
                await run.wait(lambda: not run.call.pending_offers and run.call.quiet())
                run.wire.tool(cid, 'attend', {'see': None, 'look': True, 'revisit_after_s': None})
                await run.wait(lambda: cid in run.wire.outputs)
                result = run.wire.outputs[cid]
                result = json.loads(result['output'] if isinstance(result, dict) else result)
                await run.quiet()
                assert SLOW_LOOK not in str(result['frames']), (cid, result)
                assert attention.awaited is None and attention.uplink.launches == 0, cid
            assert not run.running.done()
        assert run.result[1]['execution_status'] == 'ok', run.result
    asyncio.run(scenario())


def test_a_blind_engine_gets_no_line_and_its_socket_nothing_extra(host_world, monkeypatch):
    """The line is kept only where pictures share a socket with speech. A blind engine's session has no line, so
    no byte counter and no ping at its connection: its socket carries exactly what it did."""
    async def scenario():
        async with stack(host_world, monkeypatch, 'grok') as run:
            session = run.call.session
            assert session.line is None and session._counter is None and not session.fences
            assert run.call.attention.uplink.allowance == math.inf and not run.call.attention.uplink.proven
        assert run.result[1]['execution_status'] == 'ok', run.result
    asyncio.run(scenario())


@measured
def test_a_dense_still_screen_on_a_line_that_pauses_keeps_probing_and_returns_whole(host_world, monkeypatch):
    async def scenario():
        from PIL import Image as Pillow
        with Pillow.open(io.BytesIO(dense())) as opened:
            eighth = io.BytesIO()
            opened.convert('RGB').resize((160, 120), Pillow.LANCZOS).save(eighth, 'JPEG', quality=40)
        # The review's case: even an eighth of the side costs more than the probe.
        assert len(base64.b64encode(eighth.getvalue())) > PROBE_BYTES
        # Below the microphone's own need (Gemini's is about 46,850 B/s): the line stays paused by any measure. At
        # 47,500 B/s a probe timed 9 ms short reads the line as able to carry 3 kB/s more and lifts the pause once
        # (the disclosed residual of a line within about 2% of the microphone), and the slots are no longer tested.
        links = line(monkeypatch, 46_000, compression=None, delay=DELAY_S)
        bench = Bench(monkeypatch, links, 'gemini')
        loop = asyncio.get_running_loop()
        async with stack(host_world, monkeypatch, 'gemini') as run:
            await live(run, bench, mode='stream')
            uplink = run.call.attention.uplink
            run.page.share(True, 'screen')
            start = loop.time()
            run.page.video(dense())  # one capture: the screen stays still from here on
            await run.wait(lambda: uplink.paused, timeout=60)
            paused = loop.time()
            # The reduced picture can already have taken a retry slot. Pause does not start a new
            # schedule. Keep the slow line until the provider receives two probes and the fence answers.
            await run.wait(lambda: len(bench.received(paused)) >= 2 and not uplink.flying, timeout=60)
            probes = bench.received(paused)
            for link in links:
                link.rate = FAST
            freed = loop.time()
            await run.wait(lambda: dense() in bench.received(freed), timeout=60)
            summary = dict(source=len(dense()), eighth=len(eighth.getvalue()), paused_after=round(paused - start, 2),
                           before_pause=[len(p) for p in bench.received(start, paused)],
                           probes=[len(p) for p in probes], seconds_to_original=round(loop.time() - freed, 2),
                           after=[len(p) for p in bench.received(freed)], window=windows(run),
                           slow_facts=facts(run, SLOW_FACT), samples=bench.samples, loop_stalls=stalls(links, start))
            print('WEAK_LINE', 'gemini', 'still-paused', summary)
            assert len(probes) >= 2, summary
            assert all(len(base64.b64encode(p)) <= PROBE_BYTES for p in probes), summary
            assert 'paused' in windows(run), summary
            assert not run.running.done()
        assert run.result[1]['execution_status'] == 'ok', run.result
    asyncio.run(scenario())


@measured
def test_a_provider_that_never_answers_pings_keeps_speech_and_gets_no_second_picture(host_world, monkeypatch):
    async def scenario():
        from websockets.frames import Opcode
        native = ProviderServer.accept

        async def deaf(self, websocket):
            send_frame = websocket.protocol.send_frame
            websocket.protocol.send_frame = lambda frame: None if frame.opcode is Opcode.PONG else send_frame(frame)
            return await native(self, websocket)

        monkeypatch.setattr(ProviderServer, 'accept', deaf)
        links = line(monkeypatch, FAST, compression=None, delay=DELAY_S)
        bench = Bench(monkeypatch, links, 'gemini')
        loop = asyncio.get_running_loop()
        async with stack(host_world, monkeypatch, 'gemini') as run:
            await live(run, bench, mode='stream')
            run.page.share(True, 'screen')
            start = loop.time()
            await capturing(run, start, 6, every=0.5)
            await asyncio.sleep(1)
            pictures, gaps = bench.received(start), bench.gaps(start, loop.time())
            print('WEAK_LINE', 'gemini', 'deaf', dict(sizes=[len(p) for p in pictures], max_gap=round(max(gaps), 3),
                  loop_stalls=stalls(links, start),
                  flying=run.call.attention.uplink.flying, allowance=amount(run.call.attention.uplink.allowance)))
            assert max(gaps) < 1.0
            assert len(pictures) == 1, [len(p) for p in pictures]
            assert not run.running.done()
        assert run.result[1]['execution_status'] == 'ok', run.result  # the call ends when asked: nothing hangs
    asyncio.run(scenario())
