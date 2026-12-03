"""Voice first on a weak upload: what one picture may cost the provider socket.

A picture and the microphone share one websocket, and a websocket message cannot be interleaved: while a
picture's bytes leave, speech waits behind them. This module holds one call's allowance for pictures, in
wire bytes, and the arithmetic that sets it from what the socket itself reported: how long a fenced write
held the line (`realtime_session.JsonSession.fenced`) and how many bytes the microphone needs. It measures
nothing by itself and performs no I/O; `fit` re-encodes a picture and belongs in a worker thread.

Every number here is a transport bound. None stands in for a judgment of the mind.
"""
from __future__ import annotations

import base64
import io
import math
import time
import zlib
from collections import deque
from typing import NamedTuple, Optional

BUDGET_S = 0.4            # how long one picture may hold the line: under the page's and the hub's one second of
                          # microphone with room for a twofold miss
HOLD_CAP_S = 1.0          # the hub's microphone queue; no allowance for TCP's start goes beyond it
SHORTEST_S = 0.05         # a hold under this is round-trip jitter, not a measurement
SPREAD_S = 0.065          # how far two round trips of one route differ (measured 126-191 ms on 2026-12-03)
INITIAL_WINDOW = 14_600   # TCP's ten-segment start (RFC 6928): what a cold connection sends before its first ACK
HORIZON_S = 8.0           # speech is back on time within this long after a picture
PROBE_BYTES = 8 * 1024    # the blind retry of a paused line: 0.16 s at 50 kB/s
SLOTS_S = (1.0, 2.0, 4.0, 8.0)   # spacing of retries while the line holds the allowance; it stays at the last
GROWTH = 2                # the allowance at most doubles per measurement
RISE = 1.5                # less than this is what a round trip's jitter does to a steady line, not a recovery
MIC_WINDOW_S = 2.0        # the microphone's rate is read over this much audio
SMALLEST_SIDE = 0.125     # below an eighth of the side a screen is no longer a picture of it, only a measurement
QUALITIES = (55, 40)      # the page's own ladder below the 0.7 it captures at
ENVELOPE_BYTES = 256      # JSON around a picture and websocket framing; small beside any picture


class Rendition(NamedTuple):
    data: bytes
    mime: str
    size: tuple      # its pixels
    full: tuple      # the pixels of the page's own picture
    price: int       # wire bytes the socket is expected to carry for it
    original: bool   # the page's own bytes, untouched


def start_round_trips(size: float) -> int:
    """Extra round trips a cold ten-segment TCP start needs to move `size` bytes."""
    return max(0, math.ceil(math.log2(size / INITIAL_WINDOW + 1)) - 1)


def start_time(size: float, rtt: float) -> float:
    """How long a cold TCP start alone can hold `size` bytes on this route: each of its round trips may run
    late by the route's spread, and so may the pair of receipts that timed it."""
    return start_round_trips(size) * (rtt + SPREAD_S) + SHORTEST_S + SPREAD_S


def explained(size: float, hold: float, rtt: float) -> bool:
    """A cold TCP start alone accounts for this hold: it says nothing about the line."""
    return hold <= start_time(size, rtt)


def allowed_hold(size: float, plain: float, rtt: float) -> float:
    """The hold a write of `size` may show on a line already known to be slow.

    TCP's own start can only cost time as far as one round trip of line capacity exceeds its initial window,
    and never more round trips than a cold start needs for this size. A slow line gets the budget alone.
    """
    spare_window = plain * rtt / INITIAL_WINDOW
    ramp = rtt * min(start_round_trips(size), math.log2(spare_window)) if spare_window > 1 else 0.0
    return min(BUDGET_S + ramp, HOLD_CAP_S)


def price(data: bytes, *, deflate: bool) -> int:
    """Wire bytes of a picture message: base64 in JSON, compressed where the socket compresses."""
    encoded = base64.b64encode(data)
    if deflate:
        compressor = zlib.compressobj(wbits=-zlib.MAX_WBITS)
        encoded = compressor.compress(encoded) + compressor.flush(zlib.Z_SYNC_FLUSH)
    return len(encoded) + ENVELOPE_BYTES


def fit(data: bytes, mime: str, allowance: float, *, deflate: bool) -> Optional[Rendition]:
    """The most detailed rendition within `allowance`: the page's bytes if they fit, else pixels given up last;
    None when nothing of the picture fits.

    Every candidate is really encoded and priced: a guess from the pixel count rules out pictures that fit.
    Blocking: decoding and encoding belong in a worker thread.
    """
    from PIL import Image

    if allowance <= ENVELOPE_BYTES:
        return None  # not even an empty picture message: nothing is decoded to learn that
    raw = price(data, deflate=False)
    # Compressing only to learn a price is spent where the plain length alone would cut the picture.
    whole = raw if raw <= allowance or not deflate else price(data, deflate=True)
    with Image.open(io.BytesIO(data)) as opened:
        full = opened.size
        if whole <= allowance:
            return Rendition(data, mime, full, full, whole, True)
        image = opened.convert("RGB")

    def encoded(side, quality):
        scaled = image if side == 1.0 else image.resize(
            (max(1, round(full[0] * side)), max(1, round(full[1] * side))), Image.LANCZOS)
        out = io.BytesIO()
        scaled.save(out, "JPEG", quality=quality)
        return Rendition(out.getvalue(), "image/jpeg", scaled.size, full, price(out.getvalue(), deflate=deflate), False)

    best = None
    # Re-encoding at the page's own quality and size returns the page's picture: start one step below it.
    for quality in QUALITIES:
        best = encoded(1.0, quality)
        if best.price <= allowance:
            break
    else:
        # Then the largest side that fits, found by halving the interval: a fixed ladder leaves gaps a picture
        # with little detail cannot cross (its rungs can lie a factor of thirty apart).
        best, low, high = None, SMALLEST_SIDE, 1.0
        candidate = encoded(low, QUALITIES[-1])
        while candidate.price > allowance and max(candidate.size) > 8:
            # A dense picture can cost more than the allowance even at an eighth of its side. What goes then is
            # a measurement of the line more than a view, and the voice is told its size: without it a paused
            # line could never show that it is back.
            low, high = low / 2, low
            candidate = encoded(low, QUALITIES[-1])
        if candidate.price <= allowance:
            best = candidate
            for _ in range(5):
                middle = math.sqrt(low * high)
                candidate = encoded(middle, QUALITIES[0])
                if candidate.price <= allowance:
                    best, low = candidate, middle
                else:
                    high = middle
    return best


class Uplink:
    """One call's allowance. It outlives the call's connections: a renewal inherits what the line showed.

    A call starts unlimited, and only a hold beyond what TCP's own start explains limits it, by that excess
    alone. From then on each measurement sets the allowance from the rate it showed; a hold TCP's start explains
    can only raise it, at most twofold and no further than that write's own evidence. A line that recovered is
    back at whole pictures after a few of them; nothing ever declares it unlimited again on a small one.
    """

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.allowance = math.inf   # wire bytes one picture may cost
        self.rate = 0.0             # what the line last showed it carries, bytes per second
        self.flying = 0             # fenced pictures not acknowledged yet
        self.launches = 0           # pictures ever written: lets a look tell whether its own has gone yet
        self.proven = False         # a picture's own fence has reported: the line showed what it does with one
        self.bound = False          # the last measurement did not really raise the allowance: the line holds it
        self.free_at = 0.0          # when the speech that queued behind the last picture has caught up
        self.retry_at = 0.0         # the next slot, while the line holds the allowance
        self.slot = 0
        self.audio = deque()        # (written at, wire bytes, seconds of audio) of recent microphone writes

    # -- the microphone ---------------------------------------------------------------------------------
    def heard(self, wire: int, seconds: float) -> None:
        self.audio.append((self.clock(), wire, seconds))
        carried = sum(row[2] for row in self.audio)
        while len(self.audio) > 1 and carried - self.audio[0][2] >= MIC_WINDOW_S:
            carried -= self.audio.popleft()[2]

    def microphone(self) -> float:
        """Wire bytes per second of audio the microphone needs; zero once nothing was sent for a while (muted).

        Per second of audio, not of wall time: the hub drains late audio in a burst, and a stalled writer must
        not make speech look lighter.
        """
        if not self.audio or self.clock() - self.audio[-1][0] > MIC_WINDOW_S:
            self.audio.clear()
            return 0.0
        return sum(row[1] for row in self.audio) / max(sum(row[2] for row in self.audio), 0.02)

    # -- measurements -----------------------------------------------------------------------------------
    def opened(self, wire: int, hold: float, rtt: float) -> None:
        """A socket's opening message: a measurement of the line, never a picture's debt to speech.
        A later socket's opening can lower a limited allowance, never raise it."""
        before = self.allowance
        if before == math.inf or not explained(wire, hold, rtt):
            self.measure(wire, hold, rtt)
            self.allowance = min(before, self.allowance)
            self.bound = self.allowance < math.inf  # an opening never raises: what a limit stood, the line holds

    def launched(self) -> None:
        """A picture is being written between its two pings."""
        self.flying += 1
        self.launches += 1

    def sampled(self, wire: int, hold: float, rtt: float) -> None:
        """A picture's fence returned."""
        self.flying = max(0, self.flying - 1)
        self.proven = True
        microphone, wait = self.microphone(), 0.0
        if hold > SHORTEST_S:
            # Every picture that held the line owes speech its time, whatever it says about the allowance.
            # The wait divides by the line's spare, which a round trip's jitter can swamp on a line the
            # microphone nearly fills: the hold is read long by that jitter, and the wait never exceeds the
            # horizon the allowance itself is sized for.
            padded = hold + SPREAD_S
            spare = wire / padded - microphone
            wait = padded * microphone / spare if spare > 0 else HORIZON_S
        elif self.allowance < math.inf:
            # Too short to time, on a line already known to be slow: its bytes still took their time there, at
            # the rate the line last showed or the one this write itself proves, whichever is higher (a line
            # that has just recovered is not charged at the rate it had).
            rate = max(self.rate, wire / SHORTEST_S)
            spare = rate - microphone
            wait = wire / rate * microphone / spare if spare > 0 else HORIZON_S
        if microphone:
            self.free_at = max(self.free_at, self.clock() + min(wait, HORIZON_S))
        self.measure(wire, hold, rtt)

    def measure(self, wire: int, hold: float, rtt: float) -> None:
        hold = max(hold, 0.001)
        start = explained(wire, hold, rtt)  # a cold TCP start alone accounts for this hold
        before, plain, microphone = self.allowance, wire / hold, self.microphone()
        payback = (plain - microphone) * HORIZON_S
        # What the line showed it carries: a timed write says it outright, one too short to time only from below.
        self.rate = plain if hold > SHORTEST_S else max(self.rate, wire / SHORTEST_S)
        if before == math.inf:
            if start:
                return
            # A line that carries less than TCP's initial window per round trip is never waiting for TCP: its
            # hold is its rate. Any other is limited by its excess over what TCP's start explains: from infinity
            # at the threshold, so a few milliseconds over cut nothing.
            taken = hold if plain * rtt <= INITIAL_WINDOW else hold - start_time(wire, rtt)
            self.allowance = min(wire * BUDGET_S / taken, payback)
        else:
            formula = min(wire * allowed_hold(wire, plain, rtt) / hold, payback,
                          GROWTH * max(before, wire, PROBE_BYTES))
            # A hold TCP's start explains cannot lower the allowance, and raises it no further than this write's
            # own evidence: a tiny picture that crossed at once says nothing about a large one. Any such write
            # is worth at least the probe, so a paused line leaves its pause on it.
            self.allowance = (max(before, min(formula, max(wire * BUDGET_S / SHORTEST_S, PROBE_BYTES)))
                              if start else formula)
            if start and hold > SHORTEST_S and hold * microphone > max(payback, 0):
                # However TCP explains the hold, speech cannot catch up behind a picture this size within the
                # horizon: on a line already known to be slow, that sizes the next one.
                self.allowance = min(self.allowance, payback)
        self.allowance = max(self.allowance, 0.0)
        self.bound = self.allowance <= before or self.allowance < before * RISE

    def lost(self) -> None:
        """The socket ended under a fence: no measurement."""
        self.flying = max(0, self.flying - 1)

    # -- admission --------------------------------------------------------------------------------------
    @property
    def paused(self) -> bool:
        return self.allowance < PROBE_BYTES

    def budget(self) -> float:
        """What the next picture may cost: the allowance, or the probe when the line is paused."""
        return PROBE_BYTES if self.paused else self.allowance

    def clear(self, mine: int = 0) -> bool:
        """No fence is outstanding and the last picture's cost to speech is repaid. A paused line's probe
        waits for its slot instead: its 8 KiB are the price of learning that the line is back.

        `mine` fences are this moment's own. On a line that has carried a picture and shown no limit, the
        pictures two sharing peers show at one boundary go together, as they always did. A picture of a later
        moment waits for every fence: a line that dropped since would otherwise take a pile of them."""
        together = mine if self.allowance == math.inf and self.proven else 0
        return self.flying <= together and (self.paused or self.clock() >= self.free_at)

    def slot_due(self) -> bool:
        return self.clock() >= self.retry_at

    def took_slot(self) -> None:
        self.retry_at = self.clock() + SLOTS_S[min(self.slot, len(SLOTS_S) - 1)]
        self.slot += 1

    def grew(self) -> None:
        """A larger rendition or a new picture goes out: its retries start over, a whole first slot from now."""
        self.slot = 0
        self.took_slot()
