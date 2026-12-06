"""The source of each owner utterance in a call: the media it was recorded from and a meeting's speaker report (#3725).

Every frame sent to the engine is evidence on this connection's sent-audio timeline: its role, its peer, the speaking
reports in force when its samples reached the hub (``PeerAudio.speaking``), never a report that overtook it in the hub's
queue, and whether some of its samples arrived under none (``PeerAudio.unnamed``). A VAD start begins a recording and
its end closes it. The engine reports both after the audio they cut, so a recording takes the
frames between the positions the engine reports (``audio_ms``) and, for a bound it does not report, from the previous
boundary or up to the boundary's arrival; after an unreported end, a next recording that reports no start of its own
keeps this one's meeting provenance. An item keeps its evidence until its final caption takes it. A caption can also
identify the only outstanding unnamed recording. Overlapping unnamed recordings have no such match.

A name requires one meeting peer and participant across the recording. When the engine omits a position, all
possible frames from a known lower bound through the end must agree and carry fresh reports. An invalid position,
an uncertain preceding cut or a recording spanning connections cannot establish a name. Reports describe the audio
and never authorize a speaker.

The call retains frames since the last boundary, verdicts awaiting captions and bounded ranges of spent report IDs.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import deque
from operator import itemgetter
from typing import NamedTuple

from ouroboros import call_protocol as cp

MIXED = "mixed"  # the hub's peer id for a frame several peers' samples share
# Source changes kept between the last boundary and the newest frame. A call changes source a few times a recording;
# past this the oldest frames collapse into one aggregate that keeps their meeting provenance and names nobody.
SEGMENT_LIMIT = 1024
RESOLUTION_MS = 1  # engines report positions in whole milliseconds
_HUB, _DRIVER = "hub", "driver"  # report numberings: the hub's stamps, or this call's count for a hub that stamps none
_UNNAMED = object()


def _add_range(ranges, first, last):
    """Record inclusive report IDs. A lower ID can still belong to an independent, unused report."""
    left = bisect_left(ranges, first - 1, key=itemgetter(1))
    right = bisect_right(ranges, last + 1, key=itemgetter(0))
    if left < right:
        first, last = min(first, ranges[left][0]), max(last, ranges[right - 1][1])
    ranges[left:right] = [(first, last)]
    if len(ranges) > SEGMENT_LIMIT:  # bound fragmented history conservatively across the oldest gap
        ranges[:2] = [(ranges[0][0], ranges[1][1])]


class _Segment:
    """Consecutive frames of one role, peer, set of speaking reports and unnamed share, on the sent-audio timeline (ms).
    Collapsing older frames keeps their span, meeting provenance and report IDs."""

    __slots__ = ("start", "end", "first_end", "meeting", "peer", "reports", "names", "unnamed", "report_ranges")

    def __init__(self, start, end, meeting, peer, reports, unnamed):
        self.start, self.end, self.first_end = start, end, end  # first_end: where its first frame ends
        self.meeting, self.peer, self.reports = meeting, peer, reports  # reports: {(numbering, number, label)}
        self.names = frozenset(label for _numbering, _number, label in reports)
        self.unnamed = unnamed or not reports  # some of its samples arrived under no report
        self.report_ranges = None  # a collapsed segment retains report IDs and no participant names

    def add_report_ids(self, target):
        if self.report_ranges is None:
            for numbering, number, _ in self.reports:
                _add_range(target.setdefault(numbering, []), number, number)
        else:
            for numbering, ranges in self.report_ranges.items():
                for first, last in ranges:
                    _add_range(target.setdefault(numbering, []), first, last)

    def merged(self, later):
        """This and the next segment as one aggregate that names nobody and forgets no report number."""
        merged = _Segment(self.start, later.end, self.meeting or later.meeting, MIXED, frozenset(), True)
        merged.first_end, merged.report_ranges = self.first_end, self.report_ranges
        if merged.report_ranges is None:
            merged.report_ranges = {}
            self.add_report_ids(merged.report_ranges)
        later.add_report_ids(merged.report_ranges)
        return merged


class _Recording:
    """The retained window covers every possible frame if its lower bound is known. A resumed recording also
    remembers whether it had media on an earlier clock."""
    __slots__ = ("start", "positioned", "covered", "heard", "prior_bound")

    def __init__(self, start, positioned, covered, heard):
        self.start, self.positioned, self.covered = start, positioned, covered
        self.heard = heard
        self.prior_bound = False


class _Source(NamedTuple):
    heard: bool  # meeting provenance: the words may be the meeting's
    label: str  # the one participant the platform confirmed, or ""
    bound: bool  # a frame lay inside the recording


class InputSources:
    """Every recording's evidence by caption item, beside the speaking reports a meeting platform sends. ``hub``
    lists the peers present, so a meeting microphone counts even before its first frame."""

    def __init__(self, hub):
        self.hub = hub
        self.participants = {}  # peer_id -> active platform label -> its report, for a hub that stamps none
        self.reported = 0  # numbers this call's reports for such a hub
        self.used = {}  # numbering -> ranges of report IDs consumed by earlier recordings
        self.segments = deque()  # this connection's frames from the last boundary on, oldest first
        self.sent_ms = 0.0  # audio sent on this connection: the timeline its engine reports boundaries on
        self.kept_from = 0.0  # frames ending before this are no longer held
        self.lost_meeting_end = 0.0  # where the last meeting frame no longer held ended
        self.boundary = 0.0  # where the last recording ended: where the next one's frames begin unless reported
        self.boundary_known = True  # the beginning of a fresh stream or a positioned cut
        self.recording, self.recording_item = None, None  # input_done ends it even if recognition is pending
        self.sources = {}  # ended recordings by caption item, including a single unmatched recording
        self.unnamed_count = 0
        self.unnamed_ambiguous = False
        self.joined_heard = self.tail_heard = False  # meeting provenance waiting for the next recording
        self.meeting_seen = False  # fail-closed fallback for a caption with no frame of its own

    def meeting_mic(self):
        present = any(peer.role == cp.PEER_MEETING and peer.mic for peer in self.hub.peers())
        self.meeting_seen |= present
        return present

    def audio(self, event, rate):
        """A microphone frame sent to the engine at ``rate`` (PCM16 mono). A hub that stamps its audio names the frame
        by the reports its samples arrived under; another, by the reports in force as it is sent."""
        if not event.pcm:
            return
        meeting = event.role == cp.PEER_MEETING
        self.meeting_seen |= meeting
        start, self.sent_ms = self.sent_ms, self.sent_ms + len(event.pcm) * 500 / rate
        reports = (frozenset(self.participants.get(event.peer_id, {}).values()) if event.speaking is None
                   else frozenset((_HUB, number, label) for label, number in event.speaking))
        unnamed = not reports or event.unnamed
        last = self.segments[-1] if self.segments else None
        if (last is not None and last.report_ranges is None and last.end == start and last.meeting == meeting
                and last.peer == event.peer_id and last.reports == reports and last.unnamed == unnamed):
            last.end = self.sent_ms
            return
        self.segments.append(_Segment(start, self.sent_ms, meeting, event.peer_id, reports, unnamed))
        if len(self.segments) > SEGMENT_LIMIT:
            oldest = self.segments.popleft()
            self.segments[0] = oldest.merged(self.segments[0])

    def joined(self, peer):
        """A meeting peer joined: with its microphone on, the words around now may be the meeting's."""
        if peer.mic:
            self.meeting_seen = True
            if self.recording is not None:
                self.recording.heard = True
            else:
                self.joined_heard = True

    def left(self, peer_id):
        self.participants.pop(peer_id, None)

    def report(self, peer_id, message):
        """A meeting platform's speaking report: its name is active only while it says ``speaking``."""
        labels = self.participants.setdefault(peer_id, {})
        label = message["label"].strip()
        if not message["speaking"]:
            labels.pop(label, None)
        elif label not in labels:
            self.reported += 1
            labels[label] = (_DRIVER, self.reported, label)
        if not labels:
            del self.participants[peer_id]

    def start(self, item, audio_ms=None):
        """Utterance ``item`` begins recording at ``audio_ms`` on the sent-audio timeline, or where the engine did not
        say; a start while the previous recording never ended is that recording's end, which the engine did not
        report."""
        at = self._at(audio_ms)
        if self.recording is not None:
            self._close(at, certified=False)
        start = self.boundary if at is None else at
        # A start reported before frames already let go may hold meeting audio this call no longer sees.
        heard = (self.meeting_mic() or self.joined_heard or (at is None and self.tail_heard)
                 or start < self.lost_meeting_end)
        self.joined_heard = self.tail_heard = False
        covered = start >= self.kept_from and (at is not None or (audio_ms is None and self.boundary_known))
        self.recording = _Recording(start, at is not None, covered, heard)
        self.recording_item = item or _UNNAMED
        if not item:
            self.unnamed_count += 1
            self.unnamed_ambiguous = self.unnamed_count > 1
            self.sources.pop(_UNNAMED, None)
        while self.segments and self.segments[0].end <= start:  # frames before it belong to no recording still to come
            self._let_go(self.segments.popleft())
        self.kept_from = max(self.kept_from, start)

    def end(self, audio_ms=None):
        """The recording ended at ``audio_ms`` on the sent-audio timeline, as its engine reported, or where the engine
        did not say."""
        at = self._at(audio_ms)
        self._close(at, certified=at is not None or audio_ms is None)

    def identify(self, item, *, final):
        """Even a partial can identify a sole recording. Once two are possible, neither final proves which it was."""
        if not self.unnamed_count or item in self.sources or item == self.recording_item:
            return
        if not self.unnamed_ambiguous and (item or final):
            if self.recording_item is _UNNAMED:
                self.recording_item = item
            else:
                self.sources[item] = self.sources.pop(_UNNAMED)
        elif not final:
            return
        self.unnamed_count -= 1

    def caption_source(self, item, *, untracked, begun, complete=True, audio_ms=None):
        """Consume this item's recording, using its own VAD end if the caption precedes input_done."""
        if self.recording is not None and self.recording_item == item:
            at = self._at(audio_ms)
            self._close(at, certified=at is not None or (audio_ms is None and complete))
        source = self.sources.pop(item, None)
        if source is None and untracked and not begun:
            # A final caption is an upper bound. Only a known lower bound can place all its possible media.
            heard = self.meeting_mic() or self.joined_heard or self.tail_heard
            window = _Recording(self.boundary, False, self.boundary_known, heard)
            source = self._settle(window, self.sent_ms, certified=complete)
            self.tail_heard = source.heard
            self.boundary_known &= self.sent_ms == self.boundary
            self.joined_heard, self.boundary = False, self.sent_ms
            for segment in self.segments:
                self._let_go(segment)
            self.segments.clear()
            self.kept_from = self.sent_ms
        if source is None or not source.bound:  # unbound meeting text stays an observation
            return bool(source and source.heard) or self.meeting_mic() or self.meeting_seen, ""
        return source.heard, source.label

    def retire(self, resumed):
        """A fresh stream starts over. Native resume keeps open words on the new clock and ended words by item."""
        recording = self.recording
        if recording is not None:
            source = self._settle(recording, self.sent_ms)
            if resumed:
                recording.heard = (source.heard or self.meeting_mic()
                                   or (not (source.bound or recording.prior_bound) and self.meeting_seen))
                recording.prior_bound |= source.bound
                recording.start, recording.covered = 0.0, False
        elif resumed:
            # A late start on the resumed stream may still refer to pending media on the old clock.
            self.tail_heard |= any(s.meeting and s.end > self.boundary for s in self.segments)
        if not resumed:
            self.sources.clear()
            self.unnamed_count = 0
            self.unnamed_ambiguous = False
            self.recording, self.recording_item = None, None
            self.joined_heard = self.tail_heard = False
        self.segments.clear()
        self.boundary_known = not resumed or (recording is None and self.boundary_known and self.boundary == self.sent_ms)
        self.sent_ms = self.kept_from = self.boundary = self.lost_meeting_end = 0.0

    def _at(self, audio_ms):
        """A reported position on this timeline, or None where the engine reported none or one off the audio sent so
        far (beyond its resolution), which places nothing: the bound falls back as if unreported."""
        if audio_ms is None:
            return None
        at = float(audio_ms)
        return min(at, self.sent_ms) if 0.0 <= at <= self.sent_ms + RESOLUTION_MS else None

    def _let_go(self, segment):
        """A segment no later recording reads: a reported start before its end may still have held its meeting audio."""
        if segment.meeting:
            self.lost_meeting_end = max(self.lost_meeting_end, segment.end)

    def _close(self, at, *, certified):
        """End at the given position or at receipt. A valid end event or complete caption can confirm a name."""
        recording, item = self.recording, self.recording_item
        self.recording, self.recording_item = None, None
        if recording is None:
            return
        recording.heard |= self.meeting_mic()
        end = max(recording.start, self.sent_ms if at is None else at)
        source = self._settle(recording, end, exact=at is not None, certified=certified)
        if item is not _UNNAMED or not self.unnamed_ambiguous:
            self.sources[item] = source._replace(bound=source.bound or recording.prior_bound)
        # Frames past a reported end stay for the next recording. With none reported, they were read here: the next
        # recording keeps their meeting provenance unless it reports a start of its own.
        self.tail_heard = at is None and source.heard
        self.boundary_known = at == end or (self.boundary_known and end == self.boundary)
        self.boundary = end

    def _fresh(self, report):
        numbering, number, _ = report
        ranges = self.used.get(numbering, ())
        index = bisect_left(ranges, number, key=itemgetter(1))
        return number > 0 and (index == len(ranges) or number < ranges[index][0])

    def _settle(self, recording, end, *, exact=False, certified=False):
        """Consume reports on overlapping media. To name an unpositioned cut every possible frame must agree,
        including on freshness: a delayed boundary might select any part of that window."""
        heard, speaker, bound = recording.heard, None, False
        if end <= recording.start:
            return _Source(heard, "", False)
        used = []
        for segment in self.segments:
            if segment.end <= recording.start or segment.start >= end:
                continue
            bound = True
            heard |= segment.meeting
            used.append(segment)
            names = segment.names
            clean = (segment.meeting and segment.peer != MIXED and not segment.unnamed
                     and len(names) == 1 and "" not in names)
            if clean and not (recording.positioned and exact):
                clean = all(map(self._fresh, segment.reports))
            name = next(iter(names)) if clean else ""
            if speaker is None:  # the first frame decides whether the recording can be named at all
                fresh = any(map(self._fresh, segment.reports))
                inside = not exact or segment.first_end <= end
                speaker = (segment.peer, name) if clean and fresh and inside else ()
            elif speaker and (not clean or speaker != (segment.peer, name)):
                speaker = ()  # a report never reaches over audio another name, an unnamed share or none covered
        for segment in used:
            segment.add_report_ids(self.used)
        return _Source(heard, speaker[1] if certified and recording.covered and speaker else "", bound)
