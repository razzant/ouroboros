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


def test_an_opening_tcp_explains_leaves_an_unlimited_call_as_it_was():
    uplink = Uplink(lambda: 0.0)
    uplink.opened(14_886, 0.015, 0.21)
    assert uplink.allowance == math.inf and not uplink.bound and not uplink.paused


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

def test_fit_returns_the_pages_own_bytes_when_they_fit(screen):
    whole = price(screen, deflate=False)
    rendition = fit(screen, 'image/jpeg', whole, deflate=False)
    assert rendition.original and rendition.data == screen and rendition.mime == 'image/jpeg'
    assert rendition.size == rendition.full == (1280, 800) and rendition.price == whole


def test_fit_decodes_nothing_for_an_allowance_under_an_empty_picture_message():
    assert fit(b'not a picture', 'image/jpeg', module.ENVELOPE_BYTES, deflate=False) is None
    with pytest.raises(Exception):  # with room for a picture the bytes are read, and these are not one
        fit(b'not a picture', 'image/jpeg', 10_000, deflate=False)


def test_a_long_narrow_strip_still_has_a_probe():
    """A companion's panorama: at an eighth of its side the short side is already eight pixels and the strip
    still costs more than the probe. The halving goes on while the long side can shrink."""
    chance = random.Random(64)
    blocks = bytes(255 if byte & 1 else 0 for byte in chance.randbytes(2_048 * 8 * 3))  # saturated 8-pixel noise
    strip = Image.frombytes('RGB', (2_048, 8), blocks).resize((16_384, 64), Image.NEAREST)
    eighth = strip.resize((2_048, 8), Image.LANCZOS)
    assert price(jpeg(eighth, quality=40), deflate=False) > PROBE_BYTES
    probe = fit(jpeg(strip), 'image/jpeg', PROBE_BYTES, deflate=False)
    assert probe is not None and probe.price <= PROBE_BYTES and probe.full == (16_384, 64)
    assert min(probe.size) < 8 < max(probe.size)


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


# -- review fixes (2026-12-03) ----------------------------------------------------------------------------

def test_the_ladder_starts_below_the_quality_the_page_captures_at(screen):
    # The page captures at 0.7, so re-encoding at 70 never fitted where the original did not: the ladder is 55, 40.
    assert module.QUALITIES == (55, 40)
    rendition = fit(screen, 'image/jpeg', price(screen, deflate=False) - 1, deflate=False)
    with Image.open(io.BytesIO(screen)) as image:
        out = io.BytesIO()
        image.convert('RGB').save(out, 'JPEG', quality=55)
    assert rendition.data == out.getvalue(), 'the first rung below the original is the page\'s 55'


def test_a_dense_picture_still_has_a_probe_below_an_eighth_of_its_side():
    # High entropy at every scale down to an eighth: 2×2-pixel noise blocks at that size.
    rng = random.Random(2466)
    image = Image.frombytes('RGB', (80, 60), bytes(rng.randrange(256) for _ in range(80 * 60 * 3)))
    dense = jpeg(image.resize((1280, 960), Image.NEAREST))
    eighth = io.BytesIO()
    image.resize((1280, 960), Image.NEAREST).resize((160, 120), Image.LANCZOS).save(eighth, 'JPEG', quality=40)
    assert price(eighth.getvalue(), deflate=False) > PROBE_BYTES, 'the picture this test needs'
    rendition = fit(dense, 'image/jpeg', PROBE_BYTES, deflate=False)
    assert rendition is not None and rendition.price <= PROBE_BYTES and not rendition.original
    assert rendition.size[0] < 160 and rendition.size[1] < 120 and rendition.full == (1280, 960)


def test_the_rate_is_what_a_timed_write_showed_and_a_short_write_can_only_raise_it():
    uplink, _ = link(GEMINI_MIC)
    assert uplink.rate == 0
    uplink.measure(20_000, 0.5, 0.16)
    assert uplink.rate == pytest.approx(40_000)
    uplink.measure(1_000, 0.01, 0.16)          # 1,000 B in under 50 ms says only "at least 20 kB/s"
    assert uplink.rate == pytest.approx(40_000)
    uplink.measure(5_000, 0.01, 0.16)          # "at least 100 kB/s": wire / 0.05, never the 500 kB/s it seems
    assert uplink.rate == pytest.approx(100_000)
    uplink.measure(20_000, 1.0, 0.16)          # a timed write says it outright, also downwards
    assert uplink.rate == pytest.approx(20_000)


def test_a_write_too_short_to_time_still_pays_speech_back_on_a_limited_line():
    uplink, clock = link(GEMINI_MIC)
    uplink.allowance, uplink.rate = 19_200, 48_000
    uplink.launched()
    uplink.sampled(2_380, 0.0496, 0.16)
    expected = 2_380 / 48_000 * GEMINI_MIC / (48_000 - GEMINI_MIC)
    assert expected == pytest.approx(2.0, abs=0.05)
    assert uplink.free_at - clock.now == pytest.approx(expected, rel=0.01)
    assert not uplink.clear()

    unlimited, clock = link(GEMINI_MIC)
    unlimited.rate = 48_000
    unlimited.launched()
    unlimited.sampled(2_380, 0.0496, 0.16)
    assert unlimited.free_at <= clock.now and unlimited.clear(), 'an unlimited call waits nothing for it'

    starved, clock = link(GEMINI_MIC)
    starved.allowance, starved.rate = 19_200, 40_000   # the line carries less than the microphone needs
    starved.launched()
    starved.sampled(1_900, 0.0496, 0.16)                # too short to time there: under 40,000 B/s for 50 ms
    assert starved.free_at - clock.now == pytest.approx(8.0)

    recovered, clock = link(GEMINI_MIC)
    recovered.allowance, recovered.rate = 19_200, 50_000   # limited at 50 kB/s, and the line has just come back
    recovered.launched()
    recovered.sampled(18_243, 0.003, 0.16)
    assert recovered.free_at - clock.now < 0.05, 'this write itself shows the line: not charged at the rate it had'


def test_payback_never_moves_earlier():
    uplink, clock = link(GEMINI_MIC)
    uplink.launched()
    uplink.sampled(20_000, 0.4, 0.16)
    later = uplink.free_at
    assert later - clock.now == pytest.approx(8.0)
    uplink.launched()
    uplink.sampled(400_000, 0.4, 0.16)   # a fast picture that alone would owe a fraction of a second
    assert uplink.free_at == later


def test_an_explained_sample_whose_debt_speech_cannot_repay_lowers_a_limit():
    uplink, _ = limited_at(19_200, GEMINI_MIC)
    assert module.explained(15_000, 0.3125, 0.30)
    uplink.sampled(15_000, 0.3125, 0.30)   # 48 kB/s: 1.15 kB/s spare repays 9.2 kB of speech in the horizon
    assert uplink.allowance == pytest.approx((48_000 - GEMINI_MIC) * 8.0)
    assert uplink.allowance == pytest.approx(9_200) and uplink.bound

    fast, _ = limited_at(2_000_000, GEMINI_MIC)
    assert module.explained(16_000, 0.19, 0.19)
    fast.sampled(16_000, 0.19, 0.19)       # 84 kB/s: its debt is repaid well within the horizon
    assert fast.allowance >= 2_000_000


def test_an_opening_that_keeps_a_limit_says_the_line_holds_it():
    uplink, _ = limited_at(20_000)
    uplink.bound = True
    assert not module.explained(100_000, 0.75, 0.1)
    uplink.opened(100_000, 0.75, 0.1)      # as a sample it would raise the allowance; an opening keeps it
    assert uplink.allowance == 20_000 and uplink.bound


def test_a_line_that_carried_a_picture_without_a_limit_lets_one_moments_pictures_go_together_and_no_others():
    uplink, _ = link(GEMINI_MIC)
    uplink.launched()
    assert not uplink.clear(1), 'before any report even its own moment waits for the first fence'
    uplink.lost()
    uplink.launched()
    assert not uplink.clear(1), 'a picture lost with its socket showed nothing about the line'
    uplink.sampled(20_000, 0.01, 0.16)
    assert uplink.allowance == math.inf and uplink.clear()
    uplink.launched()
    assert uplink.flying == 1 and uplink.clear(1), 'two sharing peers\' pictures of one moment go together'
    assert not uplink.clear(), 'a later moment waits for the fence: the line may have dropped since'
    uplink.launched()
    assert uplink.clear(2) and not uplink.clear(1)

    limited, _ = limited_at(50_000)
    limited.launched()
    limited.sampled(20_000, 0.01, 0.16)
    limited.launched()
    assert not limited.clear(1), 'a limited line holds every picture behind an outstanding fence'


def test_a_line_that_stays_at_nothing_is_held_and_a_rise_from_nothing_is_a_rise():
    uplink, _ = link(GEMINI_MIC)
    for _ in range(2):  # 20 kB/s under a 46.85 kB/s microphone: nothing, and nothing again
        uplink.launched()
        uplink.sampled(20_000, 1.0, 0.16)
        assert uplink.allowance == 0 and uplink.bound
    uplink.launched()
    uplink.sampled(7_963, 0.004, 0.16)  # the probe crosses at once: the line is back
    assert uplink.allowance >= PROBE_BYTES and not uplink.bound


def test_bound_needs_a_real_rise_not_the_wobble_of_a_steady_line():
    uplink, _ = limited_at(19_905, microphone=0)
    hold = 20_000 * 0.4 / 20_014          # not explained by TCP's start: the sample sets the allowance outright
    assert not module.explained(20_000, hold, 0.16)
    uplink.sampled(20_000, hold, 0.16)
    assert uplink.allowance == pytest.approx(20_014, abs=1) and uplink.bound, 'a 0.5% rise is jitter'
    uplink.sampled(20_014, 0.002, 0.16)   # a fast write: the allowance doubles
    assert uplink.allowance == pytest.approx(2 * 20_014, abs=2) and not uplink.bound


def test_an_opening_that_measured_always_leaves_the_line_held():
    uplink, _ = link(GEMINI_MIC)
    uplink.opened(300_000, 6.0, 0.16)
    assert uplink.allowance < 300_000 and uplink.bound


@pytest.mark.parametrize('allowance', [math.inf, 19_200])
def test_a_line_with_no_spare_reads_zero_never_a_negative_allowance(allowance):
    uplink, _ = limited_at(allowance, GEMINI_MIC)
    uplink.sampled(20_000, 1.0, 0.16)     # 20 kB/s under a 46.85 kB/s microphone
    assert uplink.allowance == 0 and uplink.paused and uplink.budget() == PROBE_BYTES
