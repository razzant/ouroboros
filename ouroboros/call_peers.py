"""Mixes the microphones of a live call and sends the voice back to each participant.

The synchronous audio boundary shared by socket peers and the live turn.

Queues bound transport memory, not conversation length. Input applies backpressure;
discarded input has counted causes; control overflow refuses the slow peer.
Mixing happens when the driver drains input, so simultaneously buffered microphones
share one engine timeline instead of playing sequentially. A 20 ms mixer tick
collects asynchronously arriving microphone frames before emitting each chunk; audio that arrived late
is not held to the tick. A mixed frame keeps a
single peer's identity when possible; otherwise its id is ``mixed`` and its role
is meeting if any contributor is a meeting. Mixing never invents owner provenance.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from array import array
from collections import OrderedDict, deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from ouroboros import call_protocol as cp

# Physical transport bounds: one second of capture per track; ten minutes of
# outbound PCM, because a provider sends a whole answer many times faster than it
# plays and a slow socket drains it over the answer's length (held only while
# queued, under 60 MiB per peer at 48 kHz); a bounded count of outgoing controls,
# each as long as its words; bounded peer/track sets.
AUDIO_QUEUE_FRAMES = 50
OUTPUT_QUEUE_FRAMES = 30_000
CONTROL_QUEUE_MESSAGES = 128
MAX_PEERS = 32
MAX_STREAMS = 16
OFFERED_ITEMS = 64  # speech items whose per-peer output counts a late playback report may still need
MIX_FRAME_MS = 20
MIN_RATE = 8000
MAX_RATE = 192000


class CallPeerError(ValueError):
    """A transport refusal whose code can cross either socket door."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def _rate(rate: int) -> int:
    if type(rate) is not int or not MIN_RATE <= rate <= MAX_RATE:
        raise CallPeerError("unsupported_audio_rate")
    return rate


def _samples(pcm: bytes) -> array:
    if len(pcm) % 2:
        raise CallPeerError("invalid_pcm")
    result = array("h", pcm)
    if sys.byteorder != "little":
        result.byteswap()
    return result


def _pcm(samples: array) -> bytes:
    if sys.byteorder != "little":
        samples = array("h", samples)
        samples.byteswap()
    return samples.tobytes()


class LinearResampler:
    """Carry fractional position across frames to avoid drift and boundary clicks.

    Positions use integer sample clocks; only the final interpolation rounds.
    Keeping one previous sample makes chunked conversion identical to one feed.
    """

    def __init__(self, input_rate: int, output_rate: int):
        self.input_rate, self.output_rate = _rate(input_rate), _rate(output_rate)
        self._position = 0
        self._offset = 0
        self._tail = array("h")

    def feed(self, pcm: bytes) -> bytes:
        samples = _samples(pcm)
        if self.input_rate == self.output_rate:
            return pcm
        data = self._tail + samples
        result = array("h")
        last = self._offset + len(data) - 1
        while data:
            index, fraction = divmod(self._position, self.output_rate)
            if index > last or (fraction and index == last):
                break
            local = index - self._offset
            value = data[local]
            if fraction:
                value += round((data[local + 1] - value) * fraction / self.output_rate)
            result.append(value)
            self._position += self.input_rate
        if data:
            self._tail = data[-1:]
            self._offset = last
        return _pcm(result)

    def tail_reads(self) -> int:
        """How many of the next converted samples still read the last sample already fed, each interpolating it with the
        next feed's first: those whose clock lies before the next input sample's, on the same integer sample clock."""
        if not self._tail:
            return 0
        return max(0, -(-((self._offset + 1) * self.output_rate - self._position) // self.input_rate))


@dataclass
class _Track:
    converter: LinearResampler
    samples: array = field(default_factory=lambda: array("h"))
    # [count, speaking reports, unnamed] runs over ``samples``: the reports in force when they arrived and whether some
    # arrived under none; a converted sample interpolating two runs carries both runs' reports and unnamed share
    reported: deque = field(default_factory=deque)
    fed: tuple = (frozenset(), True)  # the reports and unnamed share of the last sample fed to ``converter``

    def arrived(self, pcm: bytes, speaking: frozenset) -> None:
        """Convert one frame's samples and queue them under the reports in force at their arrival."""
        if pcm:
            self.fed = self._convert(self.converter, pcm, (speaking, not speaking), self.fed)

    def take(self, count: int) -> tuple[set, bool]:
        """Remove the ``count`` oldest samples and their runs; return the speaking reports in force over any of them and
        whether some of them arrived under none."""
        del self.samples[:count]
        speaking, unnamed = set(), False
        while count > 0 and self.reported:
            run = self.reported[0]
            used = min(count, run[0])
            speaking |= run[1]
            unnamed |= run[2]
            run[0], count = run[0] - used, count - used
            if not run[0]:
                self.reported.popleft()
        return speaking, unnamed

    def resample(self, previous_rate: int, rate: int) -> None:
        """Convert the queued samples to ``rate`` run by run, so each run keeps only the reports it arrived under."""
        if rate == previous_rate:
            return
        converter = LinearResampler(previous_rate, rate)
        queued, runs = self.samples, tuple(self.reported)
        self.samples, self.reported = array("h"), deque()
        offset, before = 0, (frozenset(), True)
        for count, speaking, unnamed in runs:
            before = self._convert(converter, _pcm(queued[offset:offset + count]), (speaking, unnamed), before)
            offset += count

    def _convert(self, converter: LinearResampler, pcm: bytes, stamp: tuple, before: tuple) -> tuple:
        """Queue ``pcm`` converted under ``stamp`` (reports, unnamed share); every first converted sample that still
        reads the last sample fed before carries ``before``'s too. Returns ``stamp``, now the last fed sample's."""
        across = converter.tail_reads()
        converted = _samples(converter.feed(pcm))
        self.samples.extend(converted)
        across = min(across, len(converted))
        self._run(across, before[0] | stamp[0], before[1] or stamp[1])
        self._run(len(converted) - across, *stamp)
        return stamp

    def _run(self, count: int, speaking: frozenset, unnamed: bool) -> None:
        if not count:
            return
        if self.reported and self.reported[-1][1:] == [speaking, unnamed]:
            self.reported[-1][0] += count
        else:
            self.reported.append([count, speaking, unnamed])


@dataclass
class _Peer:
    info: cp.PeerInfo
    rate: int
    converter: LinearResampler
    muted: bool = False
    tracks: dict[int, _Track] = field(default_factory=dict)
    outgoing: deque = field(default_factory=deque)
    queued_audio: int = 0  # frames and controls in ``outgoing``, kept so a send never rescans it
    queued_controls: int = 0
    input_seq: int | None = None
    video_seq: int | None = None
    output_seq: int = 0
    failure: str = ""
    bound: str = ""  # the item the page credits stream-0 audio to: the last non-final ouroboros caption sent it
    speaking: dict = field(default_factory=dict)  # a meeting platform's active label -> the report that began it


@dataclass(frozen=True)
class PeerGrant:
    """Host-minted authority on this hub, bound to a skill token and directions."""

    skill: str
    token_digest: str
    mic: bool
    speaker: bool
    video: bool = False


class LiveCallHub(cp.CallHub):
    def __init__(self, spec: cp.CallSpec, *, audio_queue_frames: int = AUDIO_QUEUE_FRAMES,
                 control_queue_messages: int = CONTROL_QUEUE_MESSAGES, output_queue_frames: int = OUTPUT_QUEUE_FRAMES,
                 rates: tuple[int, int] = (24000, 24000)):
        if audio_queue_frames < 1 or control_queue_messages < 1 or output_queue_frames < 1:
            raise ValueError("queue bounds must be positive")
        self.spec, self.call_id = spec, spec.call_id
        self._condition = threading.Condition(threading.RLock())
        self._peers: dict[str, _Peer] = {}
        self._draining_peers: list[_Peer] = []
        self._grants: dict[tuple[str, str], PeerGrant] = {}
        self._events: deque = deque()
        self._video_pending: OrderedDict[str, cp.PeerVideo] = OrderedDict()
        self._last_video_at = 0.0
        self._audio_limit, self._control_limit = audio_queue_frames, control_queue_messages
        self._output_limit = output_queue_frames
        # Placeholder rates before capture begins; the selected provider must declare both at Ready.
        self._input_rate, self._output_rate = _rate(rates[0]), _rate(rates[1])
        self._epoch = 0
        # Each item's engine samples fed since its record began, and its output samples converted per peer: None where
        # they are not all the item's audio that peer's page credits to it (it began before the peer joined, a flush
        # fell between its chunks, the page binds another item).
        self._offered: OrderedDict[str, tuple[list, dict[str, int | None]]] = OrderedDict()
        self._fed = self._spliced = ""  # the item ``play`` last converted; the one a flush cut while converting
        self._mix_at = 0.0
        self._input_dropped_samples = 0
        self._input_dropped_ms = 0.0
        self._input_drop_causes = {}
        self._input_paused = False
        self._reports = 0  # numbers every accepted speaking report, across peers and rejoins
        self._closed = False
        self._owner_bye = False
        self._ouroboros_bye = False
        self._opening_watchers = set()
        # Born preparing: the call's turn is reading memory before any engine socket exists.
        self._state = {"type": "state", "state": cp.STATE_PREPARING, "reason": "", "engine": spec.engine,
                       "phase": "memory"}
        self._activity = {"type": "activity", "activity": "idle", "label": ""}
        self._turn = {"type": "turn", "turn": cp.TURN_IDLE}
        self._video = {"type": "video", "status": cp.VIDEO_OK, "kind": ""}


    @property
    def epoch(self) -> int:
        with self._condition:
            return self._epoch

    @property
    def closed(self) -> bool:
        with self._condition:
            return self._closed

    @property
    def ended_by_owner(self) -> bool:
        """The owner's surface said bye: no further connection is admitted."""
        with self._condition:
            return self._owner_bye

    @property
    def ended_by_ouroboros(self) -> bool:
        """Ouroboros hung up (its ``end_call``): the driver closes once its goodbye has been heard."""
        with self._condition:
            return self._ouroboros_bye

    def end_by_ouroboros(self) -> None:
        with self._condition:
            self._ouroboros_bye = True
            self._notify_opening_end()

    @property
    def opening_ended(self) -> bool:
        with self._condition:
            return self._closed or self._owner_bye or self._ouroboros_bye

    @contextmanager
    def watch_opening_end(self, wake):
        """Wake an owned opening across loops; ``wake`` only schedules work on its own loop."""
        with self._condition:
            if self.opening_ended:
                wake()
            else:
                self._opening_watchers.add(wake)
        try:
            yield
        finally:
            with self._condition:
                self._opening_watchers.discard(wake)

    def _notify_opening_end(self):
        while self._opening_watchers:
            self._opening_watchers.pop()()

    def _live(self) -> None:
        if self._closed:
            raise CallPeerError("call_closed")

    def grant_peer(self, skill: str, token_digest: str, *, mic: bool, speaker: bool, video: bool = False) -> PeerGrant:
        with self._condition:
            self._live()
            grant = PeerGrant(skill, token_digest, mic, speaker, video)
            # Reopening a door cannot widen a previously admitted attachment.
            prior = self._grants.get((skill, token_digest))
            if prior is not None and prior != grant:
                raise CallPeerError("peer_direction_mismatch")
            if prior is None and len(self._grants) >= MAX_PEERS:
                raise CallPeerError("peer_capacity_full")
            self._grants[(skill, token_digest)] = grant
            return grant

    def peer_grant(self, skill: str, token_digest: str) -> PeerGrant:
        with self._condition:
            self._live()
            grant = self._grants.get((skill, token_digest))
            if grant is None:
                raise CallPeerError("call_peer_not_admitted")
            return grant

    def _event(self, event: Any) -> None:
        if len(self._events) >= self._control_limit:
            raise CallPeerError("control_queue_full")
        self._events.append(event)
        self._condition.notify_all()

    def _send(self, peer: _Peer, message: bytes | str) -> None:
        if peer.failure:
            return
        audio = isinstance(message, bytes)
        count = peer.queued_audio if audio else peer.queued_controls
        limit = self._output_limit if audio else self._control_limit
        if count >= limit:
            if not audio:
                peer.failure = "control_queue_full"
                return
            oldest = next(i for i, m in enumerate(peer.outgoing) if isinstance(m, bytes))
            del peer.outgoing[oldest]
            peer.queued_audio -= 1
        peer.outgoing.append(message)
        if audio:
            peer.queued_audio += 1
        else:
            peer.queued_controls += 1

    def join(self, info: cp.PeerInfo, rate: int) -> None:
        with self._condition:
            self._live()
            _rate(rate)
            if info.role not in cp.PEER_ROLES or (info.skill and info.role == cp.PEER_OWNER):
                raise CallPeerError("peer_role_forbidden")
            if info.peer_id in self._peers:
                raise CallPeerError("peer_already_joined")
            if len(self._peers) >= MAX_PEERS:
                raise CallPeerError("peer_capacity_full")
            self._event(cp.PeerJoined(info))
            peer = _Peer(info, rate, LinearResampler(self._output_rate, rate))
            self._peers[info.peer_id] = peer
            self._send(peer, cp.encode_control(self._state))
            self._send(peer, cp.encode_control({"type": "flush", "epoch": self._epoch}))
            if self._activity["activity"] != "idle":  # a surface starts with no tool running
                self._send(peer, cp.encode_control(self._activity))
            if self._turn["turn"] != cp.TURN_IDLE:  # a surface starts idle: only another turn is news
                self._send(peer, cp.encode_control(self._turn))
            if self._video["status"] != cp.VIDEO_OK:  # a surface starts with the whole picture
                self._send(peer, cp.encode_control(self._video))

    def leave(self, peer_id: str, reason: str = "") -> None:
        with self._condition:
            peer = self._peers.pop(peer_id, None)
            if peer is not None:
                if any(track.samples for track in peer.tracks.values()):
                    self._draining_peers.append(peer)
                self._video_pending.pop(peer_id, None)
                # Reserve MAX_PEERS extra lifecycle slots so a full control queue
                # can never suppress the disconnect that frees its producer.
                self._events.append(cp.PeerLeft(peer_id, reason))
                self._condition.notify_all()

    def input_audio_evidence(self) -> dict:
        """Discard totals in samples at their discard rate and milliseconds, by cause."""
        with self._condition:
            return {"dropped_samples": self._input_dropped_samples,
                    "dropped_ms": self._input_dropped_ms,
                    "drop_causes": {cause: dict(counts) for cause, counts in self._input_drop_causes.items()}}

    def _drop_input(self, cause, samples, rate):
        if not samples:
            return
        milliseconds = samples * 1000 / rate
        self._input_dropped_samples += samples
        self._input_dropped_ms += milliseconds
        counts = self._input_drop_causes.setdefault(cause, {"samples": 0, "ms": 0.0})
        counts["samples"] += samples
        counts["ms"] += milliseconds

    def _discard_tracks(self, peer, cause):
        self._drop_input(cause, sum(len(track.samples) for track in peer.tracks.values()), self._input_rate)
        peer.tracks.clear()

    def _audio_peers(self):
        return (*self._peers.values(), *self._draining_peers)

    def pause_input(self):
        """Retain capture while the replacement provider has not declared Ready."""
        with self._condition:
            self._input_paused = True

    def receive_audio(self, peer_id: str, frame: cp.AudioFrame) -> bool:
        with self._condition:
            if self._closed:
                self._drop_input("call_closed", len(frame.pcm) // 2, frame.rate)
            self._live()
            peer = self._peers[peer_id]
            if not peer.info.mic or frame.kind != cp.FRAME_AUDIO_IN:
                self._drop_input("audio_direction_forbidden", len(frame.pcm) // 2, peer.rate)
                raise CallPeerError("audio_direction_forbidden")
            if frame.rate != peer.rate:
                self._drop_input("audio_rate_mismatch", len(frame.pcm) // 2, peer.rate)
                raise CallPeerError("audio_rate_mismatch")
            if len(frame.pcm) > cp.MAX_FRAME_PAYLOAD or len(frame.pcm) % 2:
                self._drop_input("invalid_pcm", len(frame.pcm) // 2, peer.rate)
                raise CallPeerError("invalid_pcm")
            delta = (frame.seq - peer.input_seq) & 0xFFFFFFFF if peer.input_seq is not None else 1
            # Flush retires output, not the owner's speech already in flight.
            # Allow the preceding output epoch until the browser sees the flush;
            # input sequence still rejects replay/reordering across that boundary.
            if frame.epoch not in {self._epoch, (self._epoch - 1) & 0xFFFF}:
                self._drop_input("stale_epoch", len(frame.pcm) // 2, peer.rate)
                return False
            if not 0 < delta < 0x80000000:
                self._drop_input("sequence", len(frame.pcm) // 2, peer.rate)
                return False
            if peer.muted:
                peer.input_seq = frame.seq
                self._drop_input("muted", len(frame.pcm) // 2, peer.rate)
                return False
            track = peer.tracks.get(frame.stream)
            limit = self._input_rate * MIX_FRAME_MS * self._audio_limit // 1000
            if track is not None and len(track.samples) >= limit:
                # The socket retains this frame and retries; neither sequence nor
                # resampler advances until there is room. At most one whole
                # bounded input frame extends beyond the queue threshold.
                raise CallPeerError("input_backpressure")
            if track is None:
                if len(peer.tracks) >= MAX_STREAMS:
                    self._drop_input("stream_capacity_full", len(frame.pcm) // 2, peer.rate)
                    raise CallPeerError("stream_capacity_full")
                track = _Track(LinearResampler(frame.rate, self._input_rate))
                peer.tracks[frame.stream] = track
            peer.input_seq = frame.seq
            if not any(t.samples for p in self._audio_peers() for t in p.tracks.values()):
                self._mix_at = time.monotonic() + MIX_FRAME_MS / 1000
            track.arrived(frame.pcm, frozenset(peer.speaking.items()))
            self._condition.notify_all()
            return True

    def receive_video(self, peer_id: str, frame: cp.VideoFrame) -> bool:
        from ouroboros.gateways.image_api import sniff_image_mime

        with self._condition:
            self._live()
            peer = self._peers[peer_id]
            if not peer.info.video or not isinstance(frame, cp.VideoFrame):
                raise CallPeerError("video_direction_forbidden")
            if (not 0 < len(frame.data) <= cp.MAX_VIDEO_FRAME_PAYLOAD
                    or sniff_image_mime(frame.data) != frame.mime):
                raise CallPeerError("invalid_video_frame")
            delta = (frame.seq - peer.video_seq) & 0xFFFFFFFF if peer.video_seq is not None else 1
            if frame.epoch != self._epoch or not 0 < delta < 0x80000000:
                return False
            peer.video_seq = frame.seq
            self._video_pending.pop(peer_id, None)
            self._video_pending[peer_id] = cp.PeerVideo(peer_id, peer.info.role, frame.mime, frame.data)
            self._condition.notify_all()
            return True

    def receive_control(self, peer_id: str, message: dict) -> None:
        with self._condition:
            self._live()
            peer = self._peers[peer_id]
            kind = message.get("type")
            if kind not in cp.PEER_MESSAGE_TYPES or kind == "hello":
                raise CallPeerError("invalid_call_control")
            if kind == "share" and (type(message.get("sharing")) is not bool
                    or message.get("kind") not in ("screen", "camera") or not peer.info.video):
                raise CallPeerError("invalid_call_control")
            if kind == "participant" and (not isinstance(message.get("label"), str)
                    or type(message.get("speaking")) is not bool):
                raise CallPeerError("invalid_call_control")
            if kind == "played" and not peer.info.speaker:
                raise CallPeerError("audio_direction_forbidden")
            self._event(cp.PeerControl(peer_id, peer.info.role, dict(message)))
            if kind == "participant":  # audio arriving from now on is stamped with it; audio queued before is not
                self._reports += 1
                label = message["label"].strip()
                if message["speaking"]:
                    peer.speaking.setdefault(label, self._reports)
                else:
                    peer.speaking.pop(label, None)
            if kind == "bye" and peer.info.role == cp.PEER_OWNER:
                self._owner_bye = True
                self._notify_opening_end()
            if kind == "mute":
                peer.muted = message["muted"]
                if peer.muted:
                    self._discard_tracks(peer, "muted")

    def _mix(self) -> cp.PeerAudio | None:
        if self._input_paused:
            return None
        tracks = [(p, t) for p in self._audio_peers() for t in p.tracks.values() if t.samples]
        if not tracks:
            return None
        now, chunk = time.monotonic(), self._input_rate * MIX_FRAME_MS // 1000
        # The tick gathers one chunk from every peer. Audio that arrived late (a delivery gap, a busy
        # consumer, a renewal's held input) leaves at once instead of keeping that delay for the call:
        # behind such a gap the 27.10 OpenAI calls lost 7.7 s and 26.4 s of barge-in speech.
        if now < self._mix_at and max(len(t.samples) for _, t in tracks) <= chunk:
            return None
        self._mix_at = min(self._mix_at, now) + MIX_FRAME_MS / 1000
        length = min(chunk, max(len(t.samples) for _, t in tracks))
        mixed, speaking, unnamed = [0] * length, set(), False
        for _, track in tracks:
            consumed = min(length, len(track.samples))
            for index in range(consumed):
                mixed[index] += track.samples[index]
            reports, share = track.take(consumed)
            speaking, unnamed = speaking | reports, unnamed or share
        self._draining_peers[:] = [peer for peer in self._draining_peers if any(t.samples for t in peer.tracks.values())]
        peers = {p.info.peer_id for p, _ in tracks}
        role = cp.PEER_MEETING if any(p.info.role == cp.PEER_MEETING for p, _ in tracks) else cp.PEER_OWNER
        return cp.PeerAudio(next(iter(peers)) if len(peers) == 1 else "mixed", role,
                            _pcm(array("h", (max(-32768, min(32767, v)) for v in mixed))), frozenset(speaking), unnamed)

    def next_event(self, timeout_s: float):
        deadline = time.monotonic() + max(0, timeout_s)
        with self._condition:
            while True:
                if self._events:
                    return self._events.popleft()
                now = time.monotonic()
                if self._video_pending and now - self._last_video_at >= 1.0:
                    self._last_video_at = now
                    return self._video_pending.popitem(last=False)[1]
                audio = self._mix()
                if audio is not None:
                    return audio
                remaining = deadline - time.monotonic()
                if self._closed or remaining <= 0:
                    return None
                buffered = not self._input_paused and any(t.samples for p in self._audio_peers() for t in p.tracks.values())
                wake_in = max(0, self._mix_at - time.monotonic()) if buffered else remaining
                if self._video_pending:
                    wake_in = min(wake_in, max(0, self._last_video_at + 1.0 - time.monotonic()))
                self._condition.wait(min(remaining, wake_in))

    def next_outgoing(self, peer_id: str) -> bytes | str | None:
        """A nonblocking socket poll; the hub owns all queue and epoch checks."""
        with self._condition:
            peer = self._peers.get(peer_id)
            if peer is None:
                raise CallPeerError("peer_left")
            if peer.failure:
                raise CallPeerError(peer.failure)
            if not peer.outgoing:
                return None
            message = peer.outgoing.popleft()
            if isinstance(message, bytes):
                peer.queued_audio -= 1
            else:
                peer.queued_controls -= 1
            return message

    def set_engine_rates(self, input_rate: int, output_rate: int) -> None:
        _rate(input_rate), _rate(output_rate)
        with self._condition:
            self._input_paused = False
            self._condition.notify_all()
            if (input_rate, output_rate) == (self._input_rate, self._output_rate):
                return
            previous_rate = self._input_rate
            self._input_rate, self._output_rate = input_rate, output_rate
            for peer in self._audio_peers():
                if input_rate != previous_rate:
                    for track in peer.tracks.values():
                        track.resample(previous_rate, input_rate)
                        track.converter = LinearResampler(peer.rate, input_rate)
                peer.converter = LinearResampler(output_rate, peer.rate)
            self.flush()

    def play(self, pcm: bytes, item_id: str) -> None:
        _samples(pcm)
        with self._condition:
            if self._closed:
                return
            begun = item_id in self._offered
            fed, counts = self._offered.setdefault(item_id, ([0], {}))
            fed[0] += len(pcm) // 2
            for peer in self._peers.values():
                if not peer.info.speaker:
                    continue
                count = counts.get(peer.info.peer_id, None if begun else 0)
                if peer.bound != item_id:  # the next answer's partial words came first, or the peer joined mid-item:
                    # the page credits audio to the item its last partial caption named, so name this one before its PCM
                    self._send(peer, cp.encode_control(dict(type="caption", speaker="ouroboros", text="", final=False,
                                                            item_id=item_id, replace=False)))
                    peer.bound = item_id
                if peer.failure:
                    counts[peer.info.peer_id] = None
                    continue
                converted = peer.converter.feed(pcm)
                spliced = item_id == self._spliced
                counts[peer.info.peer_id] = None if count is None or spliced else count + len(converted) // 2
                size = min(cp.MAX_FRAME_PAYLOAD, peer.rate * MIX_FRAME_MS // 1000 * 2)
                for offset in range(0, len(converted), size):
                    frame = cp.AudioFrame(cp.FRAME_AUDIO_OUT, self._epoch, peer.output_seq,
                                          peer.rate, 0, converted[offset:offset + size])
                    peer.output_seq = (peer.output_seq + 1) & 0xFFFFFFFF
                    self._send(peer, cp.encode_frame(frame))
            self._fed = item_id
            while len(self._offered) > OFFERED_ITEMS:
                self._offered.popitem(last=False)

    def offered_samples(self, peer_id: str, item_id: str, fed: int) -> int | None:
        with self._condition:  # a record that missed the item's first chunks (one evicted and resumed) proves nothing
            record = self._offered.get(item_id)
            return record[1].get(peer_id) if record and record[0][0] == fed else None

    def flush(self) -> int:
        with self._condition:
            self._epoch = (self._epoch + 1) & 0xFFFF
            self._spliced = self._fed  # fed again after this, its converter's carried sample is gone with the queue
            for peer in self._peers.values():
                # The queue holds only this hub's own encoded messages, never peer input.
                peer.outgoing = deque(m for m in peer.outgoing if isinstance(m, str)
                                      and json.loads(m)["type"] != "flush")
                peer.converter = LinearResampler(self._output_rate, peer.rate)
                peer.bound = ""  # the page forgets its stream's item at a flush (call.js): ``play`` names it again
                peer.outgoing.appendleft(cp.encode_control({"type": "flush", "epoch": self._epoch}))
                peer.queued_audio, peer.queued_controls = 0, len(peer.outgoing)
            return self._epoch

    def _broadcast(self, message: dict) -> None:
        text = cp.encode_control(message)
        # A text frame is UTF-8. Words it cannot carry (an unpaired surrogate) fail their
        # sender here, before any peer queues them, never inside one peer's socket.
        text.encode("utf-8")
        for peer in self._peers.values():
            self._send(peer, text)

    def send_state(self, state: str, reason: str = "", *, phase: str = "", detail: str = "",
                   action: str = "", notice: dict | None = None) -> None:
        if state not in cp.CALL_STATES:
            raise ValueError("unknown call state")
        extra = {key: value for key, value in (("phase", phase), ("detail", detail), ("action", action)) if value}
        if notice:
            extra["notice"] = dict(notice)
        with self._condition:
            self._state = dict(type="state", state=state, reason=reason, engine=self.spec.engine, **extra)
            self._broadcast(self._state)

    def send_activity(self, activity: str, label: str = "") -> None:
        """A tool batch runs (``working``, with the tool's own label) or ended (``idle``). A surface that joins while
        one runs learns it too."""
        if activity not in ("working", "idle"):
            raise ValueError("unknown call activity")
        with self._condition:
            self._activity = {"type": "activity", "activity": activity, "label": label}
            self._broadcast(self._activity)

    def send_turn(self, turn: str) -> None:
        """Where the turn is: the page shows Thinking while an answer is awaited and holds Speaking
        across the pauses of one answer, instead of reading phases off the audio's gaps."""
        if turn not in cp.CALL_TURNS:
            raise ValueError("unknown call turn")
        with self._condition:
            if self._turn["turn"] != turn:
                self._turn = {"type": "turn", "turn": turn}
                self._broadcast(self._turn)

    def send_video(self, status: str, kind: str = "") -> None:
        """What a slow upload leaves of the shared picture: the page says so in one quiet line, and a
        surface that joins later learns it too. An unchanged status is not news."""
        if status not in cp.CALL_VIDEO_STATUSES or kind not in ("screen", "camera", ""):
            raise ValueError("unknown call video status")
        with self._condition:
            video = {"type": "video", "status": status, "kind": kind}
            if self._video != video:
                self._video = video
                self._broadcast(video)

    def send_caption(self, speaker: str, text: str, final: bool, item_id: str = "", *, replace: bool = False) -> None:
        if speaker not in ("owner", "ouroboros"):
            raise ValueError("unknown caption speaker")
        with self._condition:
            self._broadcast(dict(type="caption", speaker=speaker, text=text, final=final,
                                 item_id=item_id, replace=replace))
            if speaker == "ouroboros" and item_id and not final:  # the page binds its stream 0 to it (call.js)
                for peer in self._peers.values():
                    peer.bound = item_id

    def peers(self) -> tuple[cp.PeerInfo, ...]:
        with self._condition:
            return tuple(peer.info for peer in self._peers.values())

    def close(self, reason: str, *, detail: str = "", action: str = "", notice: dict | None = None) -> bool:
        with self._condition:
            if self._closed:
                return False
            self._closed = True
            self._notify_opening_end()
            self._grants.clear()
            for peer in self._audio_peers():
                self._discard_tracks(peer, "call_closed")
            self._draining_peers.clear()
            self.flush()
            if self._state.get("state") != cp.STATE_CLOSED:  # the driver's own closed state (and words) stands
                self.send_state(cp.STATE_CLOSED, reason, detail=detail, action=action, notice=notice)
            self._condition.notify_all()
            return True


_HUBS: dict[str, LiveCallHub] = {}
_REGISTRY_LOCK = threading.Lock()


def open_hub(spec: cp.CallSpec) -> LiveCallHub:
    """Idempotent for one admitted spec so the door and driver share a hub."""
    with _REGISTRY_LOCK:
        hub = _HUBS.get(spec.call_id)
        if hub is not None:
            if hub.spec != spec or hub.closed:
                raise CallPeerError("call_id_conflict")
            return hub
        hub = LiveCallHub(spec)
        _HUBS[spec.call_id] = hub
        return hub


def get_hub(call_id: str) -> LiveCallHub | None:
    with _REGISTRY_LOCK:
        return _HUBS.get(call_id)


def _owner_hub_locked(chat_id: int) -> LiveCallHub | None:
    for hub in _HUBS.values():
        if not hub.closed and hub.spec.chat_id == chat_id and hub.spec.opened_by == cp.OPENED_BY_OWNER:
            return hub
    return None


def open_owner_hub(spec: cp.CallSpec) -> tuple[LiveCallHub, bool]:
    """The room's one owner call in one step: ``(open hub, False)`` to join, else ``(spec's new hub, True)``."""
    with _REGISTRY_LOCK:
        hub = _owner_hub_locked(spec.chat_id)
        if hub is not None:
            return hub, False
        hub = _HUBS[spec.call_id] = LiveCallHub(spec)
        return hub, True


def close_hub(call_id: str, reason: str = "finished", **words: Any) -> bool:
    """Close and forget a hub; return whether this call supplied the first close. ``words`` are ``LiveCallHub.close``'s."""
    with _REGISTRY_LOCK:
        hub = _HUBS.pop(call_id, None)
    return hub is not None and hub.close(reason, **words)
