"""Voice first on a weak upload: the allowance arithmetic and the renderer (razzant/ouroboros#2466)."""
import base64
import io
import math
import random
import zlib

import pytest
from PIL import Image, ImageDraw

from skills.live_conversation import uplink as module
from skills.live_conversation.uplink import PROBE_BYTES, Uplink, fit, price

GEMINI_MIC = 46_850   # measured on 2026-12-03: Gemini does not compress, so its microphone is this on the wire
OPENAI_MIC = 49_688   # measured on 2026-12-03 after the socket's own compression


class Clock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now


def link(microphone=0, *, spread=0.02):
    """An allowance whose microphone has written two seconds of audio, 20 ms per write.

    `spread` is the clock time between writes: the rate is per audio second, so it must not matter."""
    clock = Clock()
    uplink = Uplink(clock=clock)
    if microphone:
        for _ in range(100):
            uplink.heard(round(microphone * 0.02), 0.02)
            clock.now += spread
    return uplink, clock


def limited_at(allowance, microphone=OPENAI_MIC):
    uplink, clock = link(microphone)
    uplink.allowance = allowance
    return uplink, clock


def jpeg(image, quality=70):
    out = io.BytesIO()
    image.save(out, 'JPEG', quality=quality)
    return out.getvalue()


@pytest.fixture(scope='module')
def screen():
    # A text-like screen: many small dark marks on white, seeded so every run prices the same picture.
    rng = random.Random(2466)
    image = Image.new('RGB', (1280, 800), 'white')
    draw = ImageDraw.Draw(image)
    for _ in range(4000):
        x, y = rng.randrange(1280), rng.randrange(800)
        draw.rectangle([x, y, x + rng.randrange(2, 9), y + rng.randrange(2, 12)], fill=(rng.randrange(60),) * 3)
    return jpeg(image)


@pytest.fixture(scope='module')
def checkerboard():
    # Little detail and a huge original: the page's fixed ladder had gaps such a picture could not cross.
    image = Image.new('RGB', (1280, 720), (30, 60, 200))
    draw = ImageDraw.Draw(image)
    for y in range(0, 720, 4):
        for x in range(0, 1280, 4):
            if (x // 4 + y // 4) % 2:
                draw.rectangle([x, y, x + 3, y + 3], fill=(240, 220, 40))
    return jpeg(image)


# -- the allowance ----------------------------------------------------------------------------------------

def test_a_call_starts_unlimited_and_measured_good_link_traces_leave_it_unlimited():
    uplink, _ = link(GEMINI_MIC)
    assert uplink.allowance == math.inf and not uplink.paused
    traces = [
        (419_355, 0.519, 0.125), (419_355, 0.519, 0.19),   # a first picture on a fresh socket: TCP's own start
        (302_137, 0.504, 0.21), (419_355, 0.205, 0.19),    # OpenAI's first picture; a warm window
        (749, 0.0002, 0.2),                                # a tiny write
        (16_000, 0.21, 0.21), (45_000, 0.42, 0.21), (80_000, 0.424, 0.21), (150_000, 0.635, 0.21),  # cold sizes
    ]
    for wire, hold, rtt in traces:
        assert module.explained(wire, hold, rtt), (wire, hold, rtt)
        uplink.launched()
        uplink.sampled(wire, hold, rtt)
        assert uplink.allowance == math.inf, (wire, hold, rtt)


def test_a_hold_beyond_tcps_start_limits_by_its_excess_alone():
    uplink, _ = link(GEMINI_MIC)
    uplink.measure(300_000, 6.0, 0.16)
    # 50 kB/s carries 8 KB per round trip, less than TCP's initial window: such a line never waits for TCP, so its
    # hold is its rate and the budget alone sizes the picture.
    assert uplink.allowance == pytest.approx(300_000 * 0.4 / 6.0)
    # A line that carries more than that window per round trip is limited by its excess over what a cold start
    # alone may take: four round trips, each late by the route's spread, and the timing error of two receipts.
    faster, _ = link(GEMINI_MIC)
    faster.measure(300_000, 2.0, 0.16)
    start = module.start_round_trips(300_000) * (0.16 + 0.065) + 0.05 + 0.065
    assert faster.allowance == pytest.approx(300_000 * 0.4 / (2.0 - start), rel=0.001)


@pytest.mark.parametrize('wire, hold, rtt, above', [
    (302_137, 0.908, 0.21, 5 * 302_137),   # the 0.76-0.91 s jittered cold start: inside the spread, no limit at all
    (300_000, 0.5668, 0.125, 419_355),
    (302_137, 1.240, 0.21, 5 * 302_137),   # 25 ms past what TCP's start explains: a limit far above any picture
    (39_532, 0.236, 0.125, 419_355),       # the measured Gemini setup, its receipts one late round trip apart
])
def test_a_few_milliseconds_of_excess_cut_nothing_a_picture_needs(wire, hold, rtt, above):
    uplink, _ = link(GEMINI_MIC)
    uplink.measure(wire, hold, rtt)
    assert uplink.allowance > above


@pytest.mark.parametrize('line, microphone, rtt, opening, settled', [
    (50_000, GEMINI_MIC, 0.16, 300_000, 20_000),
    # At this round trip a 47 KB picture's 0.59 s is within what two late TCP round trips explain, so the
    # first limit stands: such a sample cannot lower it. Speech is kept by the payback, not by a smaller picture.
    (80_000, OPENAI_MIC, 0.21, 302_137, 47_177),
])
def test_a_slow_line_settles_on_pictures_it_can_carry(line, microphone, rtt, opening, settled):
    uplink, _ = link(microphone)
    uplink.opened(opening, opening / line, rtt)
    seen = []
    for _ in range(12):
        size = uplink.budget()
        uplink.launched()
        uplink.sampled(size, size / line, rtt)
        seen.append(uplink.allowance)
    assert seen[-1] == pytest.approx(settled, rel=0.01)
    assert all(value == pytest.approx(settled, rel=0.01) for value in seen[-6:]), 'it stays there'


def test_a_tiny_original_never_lifts_a_limit():
    uplink, _ = link(GEMINI_MIC)
    uplink.opened(39_532, 39_532 / 50_000, 0.16)
    limit = uplink.allowance
    assert limit < 39_532
    uplink.launched()
    uplink.sampled(2_000, 0.04, 0.16)
    assert uplink.allowance == limit and uplink.allowance < 419_355

    uplink, _ = link(OPENAI_MIC)
    uplink.launched()
    uplink.sampled(302_137, 3.78, 0.21)
    limit = uplink.allowance
    assert limit < 302_137
    uplink.launched()
    uplink.sampled(749, 0.0002, 0.21)
    assert uplink.allowance == limit, 'nothing declares the call unlimited again'


def test_an_explained_sample_cannot_lower_a_limit_and_raises_it_only_as_far_as_its_evidence():
    uplink, _ = limited_at(35_000)
    uplink.sampled(3_000, 0.037, 0.21)
    assert uplink.allowance == 35_000, 'a small fast write is no evidence for a picture twice as large'
    uplink.sampled(35_000, 0.002, 0.21)
    assert uplink.allowance == 70_000, 'growth is at most twofold per write'
    uplink, _ = limited_at(35_000)
    for _ in range(5):
        size = uplink.allowance
        uplink.sampled(size, 0.002, 0.21)
    assert uplink.allowance > 302_137


def test_a_fast_write_is_worth_at_least_the_probe():
    uplink, _ = link(GEMINI_MIC)
    uplink.measure(20_000, 1.0, 0.16)   # 20 kB/s under a 46.85 kB/s microphone: no spare at all
    assert uplink.paused
    uplink.measure(749, 0.0002, 0.16)
    assert not uplink.paused and uplink.allowance >= PROBE_BYTES


def test_an_opening_on_a_limited_call_lowers_but_never_raises():
    uplink, _ = limited_at(20_000)
    uplink.opened(14_886, 0.015, 0.21)
    assert uplink.allowance == 20_000
    # Beyond TCP's start, yet as a sample it would set about 200 KB: an opening is not a picture's climb.
    uplink.opened(300_000, 1.0, 0.16)
    assert uplink.allowance == 20_000
    uplink.opened(300_000, 12.0, 0.16)
    assert uplink.allowance < 20_000


# -- payback ----------------------------------------------------------------------------------------------

def test_a_held_picture_owes_speech_its_time_before_the_next_one():
    uplink, clock = link(GEMINI_MIC)
    uplink.launched()
    uplink.sampled(20_000, 20_000 / 50_000, 0.16)   # 50 kB/s: the picture's line is below the microphone's need
    assert not uplink.paused
    assert uplink.free_at - clock.now == pytest.approx(8.0)
    assert not uplink.clear()
    clock.now += 7.9
    assert not uplink.clear()
    clock.now += 0.2
    assert uplink.clear()


def test_payback_pads_the_hold_by_the_round_trip_spread():
    uplink, clock = link(OPENAI_MIC)
    hold = 35_400 / 80_000
    uplink.launched()
    uplink.sampled(35_400, hold, 0.21)
    microphone = round(OPENAI_MIC * 0.02) / 0.02
    padded = hold + 0.065
    assert uplink.free_at - clock.now == pytest.approx(padded * microphone / (35_400 / padded - microphone))
    assert uplink.free_at - clock.now == pytest.approx(1.26, abs=0.01)


def test_an_explained_picture_still_pays_for_the_speech_it_held():
    uplink, clock = link(GEMINI_MIC)
    uplink.launched()
    uplink.sampled(15_000, 0.3, 0.3)
    assert uplink.allowance == math.inf, 'the sample itself says nothing about the line'
    assert uplink.free_at - clock.now == pytest.approx(8.0)
    assert not uplink.clear()


def test_nothing_waits_when_the_microphone_is_muted_or_the_hold_was_jitter():
    uplink, clock = link()
    uplink.launched()
    uplink.sampled(20_000, 0.4, 0.16)
    assert uplink.clear()
    uplink, clock = link(GEMINI_MIC)
    uplink.launched()
    uplink.sampled(2_000, 0.05, 0.16)
    assert uplink.clear()


def test_the_microphone_rate_is_per_audio_second_and_stops_when_nothing_is_heard():
    burst, burst_clock = link(GEMINI_MIC, spread=0.005)   # two seconds of audio drained in half a second
    steady, steady_clock = link(GEMINI_MIC)
    assert burst.microphone() == pytest.approx(GEMINI_MIC)
    assert steady.microphone() == pytest.approx(burst.microphone())
    steady_clock.now += 2.01
    assert steady.microphone() == 0


# -- pause and slots --------------------------------------------------------------------------------------

def test_a_line_without_spare_pauses_and_its_probe_waits_for_slots_not_payback():
    uplink, clock = link(GEMINI_MIC)
    uplink.launched()
    uplink.sampled(20_000, 1.0, 0.16)
    assert uplink.paused and uplink.budget() == PROBE_BYTES
    assert uplink.free_at > clock.now and uplink.clear(), 'a paused probe is never held by payback'

    spacing = []
    for _ in range(5):
        start = clock.now
        uplink.took_slot()
        assert not uplink.slot_due()
        clock.now = uplink.retry_at
        assert uplink.slot_due()
        spacing.append(uplink.retry_at - start)
    assert spacing == pytest.approx([1, 2, 4, 8, 8])
    # A larger rendition or a new picture starts the slots over, a whole first slot from then: the same picture
    # is not sent again the moment its report returns.
    start = clock.now
    uplink.grew()
    assert not uplink.slot_due() and uplink.retry_at - start == pytest.approx(1)
    clock.now = uplink.retry_at
    uplink.took_slot()
    assert uplink.retry_at - clock.now == pytest.approx(2)


def test_an_outstanding_fence_blocks_until_each_launch_is_reported():
    uplink, _ = link(GEMINI_MIC)
    uplink.measure(20_000, 1.0, 0.16)
    assert uplink.paused and uplink.clear()
    uplink.launched()
    assert not uplink.clear()
    uplink.sampled(PROBE_BYTES, 1.0, 0.16)
    assert uplink.clear()
    uplink.launched()
    uplink.launched()
    uplink.lost()
    assert not uplink.clear(), 'two launches need two reports'
    uplink.sampled(PROBE_BYTES, 1.0, 0.16)
    assert uplink.clear()


def test_bound_says_whether_the_last_sample_raised_the_allowance():
    uplink, _ = limited_at(35_000)
    uplink.sampled(3_000, 0.037, 0.21)
    assert uplink.bound
    uplink.sampled(35_000, 0.002, 0.21)
    assert not uplink.bound
    uplink.sampled(70_000, 3.0, 0.21)
    assert uplink.bound


# -- the renderer -----------------------------------------------------------------------------------------

def test_fit_returns_the_pages_own_bytes_when_they_fit_and_nothing_above_them(screen):
    whole = price(screen, deflate=False)
    rendition = fit(screen, 'image/jpeg', whole, deflate=False)
    assert rendition.original and rendition.data == screen and rendition.mime == 'image/jpeg'
    assert rendition.size == rendition.full == (1280, 800) and rendition.price == rendition.whole == whole
    assert fit(screen, 'image/jpeg', math.inf, deflate=False, above=whole) is None
    assert fit(screen, 'image/jpeg', math.inf, deflate=False, above=whole + 1) is None


def test_a_full_size_picture_at_lower_quality_is_preferred_to_fewer_pixels(screen):
    allowance = price(screen, deflate=False) - 1
    rendition = fit(screen, 'image/jpeg', allowance, deflate=False)
    assert not rendition.original and rendition.mime == 'image/jpeg'
    assert rendition.size == rendition.full == (1280, 800)
    assert rendition.price <= allowance
    assert Image.open(io.BytesIO(rendition.data)).format == 'JPEG'


@pytest.mark.parametrize('allowance', [20_000, 60_000, 150_000])
def test_fit_fills_a_smaller_allowance_with_the_largest_side_that_fits(screen, allowance):
    rendition = fit(screen, 'image/jpeg', allowance, deflate=False)
    assert not rendition.original and rendition.price <= allowance
    assert rendition.price >= 0.6 * allowance, 'the halving search fills the budget'
    assert rendition.price == price(rendition.data, deflate=False), 'every candidate is really encoded and priced'
    with Image.open(io.BytesIO(rendition.data)) as image:
        assert image.size == rendition.size < (1280, 800)


def test_a_picture_with_little_detail_climbs_back_to_its_original_across_ladder_gaps(checkerboard):
    uplink, _ = link()
    uplink.measure(20_000, 10.0, 0.16)
    assert uplink.paused
    prices = []
    for _ in range(10):
        budget = uplink.budget()
        rendition = fit(checkerboard, 'image/jpeg', budget, deflate=False)
        assert rendition is not None and rendition.price <= budget
        prices.append(rendition.price)
        if rendition.original:
            break
        uplink.launched()
        uplink.sampled(rendition.price, 0.002, 0.16)
    assert rendition.original and rendition.data == checkerboard, prices
    assert sum(a == b for a, b in zip(prices, prices[1:])) <= 1, prices


def test_price_follows_the_sockets_own_compression(screen):
    plain, compressed = price(screen, deflate=False), price(screen, deflate=True)
    assert compressed < plain
    compressor = zlib.compressobj(wbits=-zlib.MAX_WBITS)
    reference = len(compressor.compress(base64.b64encode(screen)) + compressor.flush()) + module.ENVELOPE_BYTES
    assert compressed == pytest.approx(reference, rel=0.02)

    allowance = (plain + compressed) // 2
    kept = fit(screen, 'image/jpeg', allowance, deflate=True)
    assert kept.original and kept.data == screen and kept.price == compressed
    assert not fit(screen, 'image/jpeg', allowance, deflate=False).original


def test_fit_returns_nothing_when_even_the_smallest_rendition_does_not_fit(screen, checkerboard):
    assert fit(screen, 'image/jpeg', 200, deflate=False) is None
    assert fit(checkerboard, 'image/jpeg', 200, deflate=True) is None
