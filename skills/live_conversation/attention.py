"""The mind chooses when live sources are delivered; a frame never offers a turn."""
from __future__ import annotations

import asyncio
import base64
import json
import math
from time import monotonic
from hashlib import sha256

from ouroboros import call_protocol as cp
from ouroboros.contracts.live_conversation import CallTool, Video
from ouroboros.contracts.realtime import RealtimeSetupError
from ouroboros.tool_call_log import current_tool_call_id

from .uplink import Rendition, Uplink, fit


FRAME_UNAVAILABLE = 'The shared frame could not be saved; ask what is on the screen.'
FRAME_NOT_SAVED = 'The shared frame could not be saved as a file.'
SLOW_LOOK = ('No pixels were attached this time: an earlier picture is still on its way, or a slow upload has paused '
             'pictures. What you last received of this source stays in view.')


class Owed:
    """A picture whose original the voice does not have yet, and the best it has received instead."""

    def __init__(self, frame, digest):
        self.frame, self.digest = frame, digest
        self.price = 0             # wire bytes of the best rendition delivered
        self.last = None           # the most detailed rendition the allowance `made` allows of it: one search
        self.made = None           # per allowance, also sent again as the measurement when nothing better fits


class Attention:
    def __init__(self, host):
        self.host = host
        self.mode = 'turns'
        self.frames = {}
        self.kinds = {}
        self.seen = {}  # source -> digest of the page's picture the voice has in full
        self.looks = {}
        self.revisit_at = None
        # Voice first on a weak upload (razzant/ouroboros#2466): pictures share the provider socket with speech, so
        # each goes only as large as the line showed it can carry. The allowance belongs to the call, not a socket.
        self.uplink = Uplink()
        self.owed = {}   # source -> Owed
        self.small = {}  # source -> (its pixels, the page's): the voice's latest picture of it has pixels missing
        self.told = {}   # source -> 'reduced' | 'paused': what the voice and the call window last heard
        self.notes = []  # host facts the driver has yet to tell
        self.session = None
        self.sending = False
        self.awaited = None  # the line's count of pictures written when a look chose its own, until that one goes

    def frame(self, event):
        peer, frame = event.peer_id, Video(event.data, event.mime, event.peer_id)
        owed = self.owed.get(peer)
        if owed is not None and owed.frame.data != event.data:
            del self.owed[peer]  # what was owed of an older capture is out of date: a stream delivers the new one
            if self.mode != 'stream' and not owed.price:
                # Nothing of the turn's or offer's picture has gone yet (the line was busy at its moment): the newer
                # capture goes in its place, unless the voice already holds that one in full.
                digest = sha256(event.data).hexdigest()
                if self.seen.get(peer) != digest:
                    self.owed[peer] = Owed(frame, digest)
        self.frames[peer] = frame

    async def framed(self, event, session):
        self.frame(event)
        # A blind stream retains its latest source but offers no turn per frame.
        if self.mode == 'stream' and self.host.model.vision:
            await self.deliver(session)

    def shared(self, event):
        """The host fact of a share a peer began or ended; none for one already known."""
        peer, message = event.peer_id, event.message
        before, kind = self.kinds.get(peer), message['kind']
        if message['sharing']:
            if before == kind:
                return None
            self.kinds[peer] = kind
        else:
            if before != kind:
                return None
            self.kinds.pop(peer, None)
            self.forget(peer)
        actor = 'The owner' if event.role == cp.PEER_OWNER else f'Meeting peer {peer}'
        return f"{actor} {'started' if message['sharing'] else 'stopped'} showing the {kind}."

    def forget(self, peer):
        self.frames.pop(peer, None)
        self.seen.pop(peer, None)
        self.owed.pop(peer, None)
        self.small.pop(peer, None)
        if self.told.pop(peer, None):  # a share that ends takes its notice with it: nothing recovered
            self.window('ok', peer)
        self.kinds.pop(peer, None)

    def refit(self, rows):
        """A fresh conversation: pixels are transport state, so every picture is owed in full again."""
        self.seen.clear()  # blind frame facts are already in the fit
        self.owed.clear()
        self.small.clear()
        self.awaited = None
        self.include_images(rows)

    def window(self, status, source):
        """The call window's one line: this source's news, or what another shared source is still told."""
        send = getattr(getattr(self.host, 'hub', None), 'send_video', None)
        if send is None:
            return
        if status == 'ok' and self.told:
            source, status = next(reversed(self.told.items()))
        send(status, self.kinds.get(source, ''))

    # -- pictures for a seeing engine, within what the line allows ---------------------------------------
    async def show(self, session, source, frame, digest, since):
        if not getattr(session, 'fences', False):
            # No measured line on this transport: the page's own bytes. Input-start, stream and offer tasks
            # may overlap at a socket await, so the delivery is claimed before yielding.
            self.seen[source] = digest
            try:
                await session.send(frame)
            except BaseException:
                if self.seen.get(source) == digest:
                    self.seen.pop(source, None)
                raise
            return
        owed = self.owed.get(source)
        if owed is None or owed.digest != digest:
            # A newer picture replaces an older debt. The line's retry slots are the line's: a new capture does
            # not restart them, or a paused line under a changing screen would never reach its probe.
            self.owed[source] = Owed(frame, digest)
        await self.attempt(session, source, since=since)

    async def rendition(self, owed, budget, session):
        if budget == math.inf:  # the line has shown no limit: the page's own bytes, nothing decoded or priced
            return Rendition(owed.frame.data, owed.frame.mime, None, None, 0, True)
        try:
            return await asyncio.to_thread(fit, owed.frame.data, owed.frame.mime, budget,
                                           deflate=bool(getattr(session, 'compresses', False)))
        except Exception:  # noqa: BLE001 - whatever a decoder says of bytes it cannot read
            # A frame that cannot be decoded cannot be made smaller, and the line cannot carry it whole: this
            # one is dropped, and the next capture, speech and every other source go on.
            for source, other in tuple(self.owed.items()):
                if other is owed:
                    del self.owed[source]
            return None

    async def attempt(self, session, source, *, timer=False, since=None):
        """Send the best rendition the line allows of a picture still owed. `timer` marks the driver's own
        revisit, as opposed to a turn, a look or a new frame; `since` is the line's count of pictures written
        when this delivery boundary began: what it launched itself is one moment's (`Uplink.clear`)."""
        line, owed = self.uplink, self.owed.get(source)
        mine = 0 if since is None else line.launches - since
        if owed is None or self.sending or not line.clear(mine) or self.awaited == line.launches:
            return False  # also while a look's own picture is still on its way with its tool's result
        held = line.paused or line.bound  # the line itself, not the doubling, keeps the allowance where it is
        if timer and self.mode != 'stream' and held and owed.price:
            # On the clock, only a stream re-sends what the line holds back. A turn's or a requested offer's picture
            # that could not go at its moment still goes; a look that was refused left no debt at all.
            return False
        budget = line.budget()
        self.sending = True
        try:
            if owed.made != budget:
                owed.last, owed.made = await self.rendition(owed, budget, session), budget
            shown = owed.last
            # More than the voice holds goes at once. Anything else is the measurement: the same picture again
            # (or a paused line's probe), on its slots while the line holds the allowance where it is.
            fresh = shown is not None and not line.paused and (shown.original or shown.price > owed.price)
            if not fresh:
                if (held or shown is None) and not line.slot_due():
                    return False
                if shown is None:
                    line.took_slot()  # nothing of it fits at all: ask again a slot later, not on every pass
                    return False
            if self.owed.get(source) is not owed or not line.clear(mine):
                return False  # a newer picture, the end of the share or another write took its place meanwhile
            await session.send(Video(shown.data, shown.mime, source))
            if fresh:
                line.grew()
            elif held:
                line.took_slot()
        finally:
            self.sending = False
        if self.owed.get(source) is owed:  # a share that stopped or restarted under the write keeps its own record
            self.owed[source] = self.owed.pop(source)  # to the back: every owed source gets its turn at a slot
            self.delivered(source, owed, shown)
        return True

    def delivered(self, source, owed, shown):
        """What the voice now has of this picture. Its original ends the debt and any notice about it; a pause
        also ends with the first full-size picture of a line that carries pictures again."""
        if shown.original:
            self.seen[source] = owed.digest
            if self.owed.get(source) is owed:
                del self.owed[source]
        else:
            # The provider keeps one picture of a source: an exact older capture it held is replaced by this one.
            self.seen.pop(source, None)
            owed.price = max(owed.price, shown.price)  # the most detailed it received, not a later probe
        # The notice follows what the voice sees of the source, whichever capture it was: a changing screen
        # replaces the debt every second, and the news must not depend on catching one before the next.
        if shown.size != shown.full:
            self.small[source] = (shown.size, shown.full)
            return
        self.small.pop(source, None)
        if not shown.original and (self.told.get(source) != 'paused' or self.uplink.paused):
            return  # lower detail at full size is silent; a reduction ends with the exact picture it promised
        if self.told.pop(source, None):
            if not self.told:
                self.notes.append('The upload carries shared pictures at full size again.')
            self.window('ok', source)

    async def looked(self, source, frame, digest, spent):
        """A requested look within what the line allows now; None when no pixels can go yet. The sources of one
        look share the allowance (`spent`). The write itself follows with the tool's result."""
        session, line = self.session, self.uplink
        if not getattr(session, 'fences', False):
            self.seen[source] = digest
            return Rendition(frame.data, frame.mime, None, None, 0, True)
        if (self.sending or source not in self.frames or not line.clear() or self.awaited == line.launches
                or line.paused and not line.slot_due()):
            return None  # also behind an earlier look's picture that has not gone yet; no debt is touched
        owed = self.owed.get(source)
        if owed is None or owed.digest != digest:
            owed = Owed(frame, digest)
        self.sending = True  # no other delivery of it while this one is being chosen
        try:
            shown = await self.rendition(owed, line.budget() - spent, session)
        finally:
            self.sending = False
        if shown is None or source not in self.frames:
            return None  # nothing of it fits, or the share ended while its picture was made: no debt, no pixels
        self.owed[source] = owed
        self.delivered(source, owed, shown)
        return shown

    async def tend(self, session):
        """Between peer events: pictures still owed go when the line allows; what changed is told once."""
        if self.owed and getattr(session, 'fences', False) and self.host.model.vision:
            for source in tuple(self.owed):
                if await self.attempt(session, source, timer=True):
                    break
        line = self.uplink
        if not line.flying and (line.paused or line.bound):
            # Only pixels the line itself keeps back are news: not a climb that is still doubling, and not a
            # full-size picture at lower detail (the page's own ladder does that silently to fit its cap).
            for source in tuple({**self.owed, **self.small} if line.paused else self.small):
                status = 'paused' if line.paused else 'reduced'
                if self.told.get(source) == status:
                    continue
                self.told[source] = status
                kind = self.kinds.get(source) or 'shared picture'
                if status == 'paused':
                    self.notes.append(f'Slow upload: {kind} pictures are paused; the line carries little '
                                      'beyond the voice. They return when it allows.')
                else:
                    (w, h), (fw, fh) = self.small[source]
                    self.notes.append(f'Slow upload: the {kind} ({fw}×{fh}) now reaches you reduced to {w}×{h}. '
                                      'Its exact picture is kept and follows when the line allows.')
                self.window(status, source)
        notes, self.notes = self.notes, []
        return notes

    async def retained(self, frame):
        retain = getattr(self.host, 'retain_frame', None)
        try:
            path = await retain(frame.data, frame.mime, source=frame.source) if retain else ''
        except (OSError, RealtimeSetupError) as exc:
            if isinstance(exc, RealtimeSetupError) and exc.code != 'frame_retention':
                raise
            path = ''
        return path or ''  # a failed save is said in words on every route; a seeing route still gets its pixels

    async def deliver(self, session, *, requested=False):
        """An input/offer boundary, or stream delivery. No response is opened here."""
        if self.mode == 'asked' and not requested:
            return []
        rows, since = [], self.uplink.launches
        # Sources still owed a picture go first, in the order their turns left them: on a line that carries one
        # picture per boundary every sharing peer gets its turn. A healthy line owes nothing and keeps its order.
        for source in (*self.owed, *(source for source in self.frames if source not in self.owed)):
            frame = self.frames.get(source)
            if frame is None:
                continue
            digest = sha256(frame.data).hexdigest()
            if self.seen.get(source) == digest:
                continue
            if self.host.model.vision:
                await self.show(session, source, frame, digest, since)
                continue
            # Input-start, stream and offer tasks may overlap at a socket/store await.
            # Claim this delivery before yielding, without holding a lock across host custody.
            self.seen[source] = digest
            try:
                path = await self.retained(frame)
                detail = (f'{path}. This engine is blind; vlm_query with this file_path reads this exact remote frame.'
                          if path else FRAME_UNAVAILABLE)
                fact = f'Latest {self.kinds.get(source, "shared frame")} from peer {source}: {detail}'
                row = {'role': 'user', 'content': '[Host fact; not owner words]\n' + fact}
                record = getattr(self.host, 'record_fact', None)
                await (record(fact) if record is not None else self.host.observe_context(row))
                rows.append({**row, '_canonical': True})
            except BaseException:
                if self.seen.get(source) == digest:
                    self.seen.pop(source, None)
                raise
        return rows

    async def attend(self, arguments):
        if (not isinstance(arguments, dict) or set(arguments) - {'see', 'look', 'revisit_after_s'}
                or arguments.get('see') not in (None, 'turns', 'stream', 'asked')
                or arguments.get('look') is not None and type(arguments['look']) is not bool):
            raise ValueError('attend takes see (turns, stream, asked or null) and look (boolean or null)')
        revisit = arguments.get("revisit_after_s")
        if revisit is not None and (type(revisit) not in (int, float) or not math.isfinite(revisit) or revisit < 0):
            raise ValueError("revisit_after_s must be finite nonnegative seconds or null")
        before = self.mode
        self.mode = arguments.get('see') or self.mode
        result = {'mode': self.mode, 'changed': self.mode != before}
        if revisit is not None:
            self.revisit_at = monotonic() + revisit
            result['revisit_after_s'] = revisit
            result['revisit'] = ('One request gives one look at the first quiet moment after that time, even if speech '
                                 'or another offer intervenes. Ask again from that look to keep watching.')
        if arguments.get('look'):
            frames, images, spent = [], [], 0
            sources = tuple(self.frames.items())
            # Every file is saved first: from the first rendition chosen to the claim below nothing yields to
            # another delivery (`sending` covers each choice), so no picture of this look goes twice.
            paths = [await self.retained(frame) for _, frame in sources]
            for (source, frame), path in zip(sources, paths):
                frames.append({'source': source, 'kind': self.kinds.get(source, ''),
                               **({'file_path': path} if path else
                                  {'error': FRAME_NOT_SAVED if self.host.model.vision else FRAME_UNAVAILABLE})})
                digest = sha256(frame.data).hexdigest()
                if self.host.model.vision and self.seen.get(source) != digest:
                    shown = await self.looked(source, frame, digest, spent)
                    if shown is None:
                        frames[-1]['pixels'] = SLOW_LOOK
                        continue
                    spent += shown.price
                    cut = ('' if shown.original else '; at lower detail by a slow upload' if shown.size == shown.full
                           else f'; reduced to {shown.size[0]}×{shown.size[1]} of {shown.full[0]}×{shown.full[1]} '
                                'by a slow upload')
                    images.append({'role': 'user', '_call_frame_source': source, '_call_frame_digest': digest,
                        '_call_frame_original': shown.original, 'content': [
                        {'type': 'text', 'text': f'[attend result; peer {source}{cut}; exact frame: {path or "not saved"}]'},
                        {'type': 'image_url', 'image_url': {'url': 'data:' + shown.mime + ';base64,'
                            + base64.b64encode(shown.data).decode()}, '_source_path': path,
                            '_capture_source': 'attend:' + source}]})
                    if not shown.original:
                        frames[-1]['pixels'] = cut[2:] + ('; the file is the exact frame' if path else '')
                elif self.host.model.vision:
                    frames[-1]['already_visible'] = True
            if images and getattr(self.session, 'fences', False):
                self.awaited = self.uplink.launches  # until this look's own pictures are written with its result
                if self.uplink.paused or self.uplink.bound:
                    self.uplink.took_slot()  # one look is one attempt, however many sources it shows
            result['frames'] = frames
            result['reader'] = 'vlm_query(file_path=...)' if not self.host.model.vision else 'images follow; unchanged frames are already visible'
            # Tool text keeps exact source paths in canonical history. The ordinary
            # ToolOutputs image lane carries their pixels, without changing CallTool's str result.
            self.looks[current_tool_call_id()] = images
        return json.dumps(result, ensure_ascii=False)

    def revisit_due(self):
        return self.revisit_at is not None and monotonic() >= self.revisit_at

    def include_images(self, rows):
        """A refitted look already brings its exact pixels with the pending offer."""
        for row in rows:
            if (row.get("_call_frame_source") and row.get("_call_frame_digest") and row.get("_call_frame_original", True)
                    and isinstance(row.get("content"), list)
                    and any(part.get("type") == "image_url" for part in row["content"])):
                self.seen[row["_call_frame_source"]] = row["_call_frame_digest"]
                if self.told.pop(row["_call_frame_source"], None):  # the exact picture rides the fit itself
                    self.window('ok', row["_call_frame_source"])

    def tool_outputs(self, calls, changes):
        """Attach requested images once; a deliberate look continues even on a blind route."""
        images, continue_ids = [], set()
        for call in calls:
            if call['function']['name'] != 'attend':
                continue
            try:
                result = next(row['content'] for row in changes if row.get('tool_call_id') == call['id'])
                looked = 'frames' in json.loads(result)
            except (StopIteration, TypeError, ValueError):
                looked = False
            if looked:
                continue_ids.add(call['id'])
                images.extend(self.looks.pop(call['id'], []))
        return images, tuple(cid for cid in changes.silent if cid not in continue_ids)


def attend_tool():
    async def attend(host, arguments):
        return await host.state['attention'].attend(arguments)

    return CallTool('attend', 'Choose how I watch: turns (latest unseen frame with each turn), stream '
        '(every new frame), asked (only when I look). look=true returns the latest live sources and continues '
        'this turn; unchanged images are already visible. With no change, finish this turn without words. '
        'Null means no change; false does not ask to look. revisit_after_s names seconds until one offer with the current view, '
        'at the next quiet moment. There is no default or repeat. Speech and other offers do not cancel it. '
        'One request gives one look; ask again from that look to keep watching.',
        {'type': 'object', 'properties': {
            'see': {'type': ['string', 'null'], 'enum': ['turns', 'stream', 'asked', None]},
            'look': {'type': ['boolean', 'null']},
            'revisit_after_s': {'type': ['number', 'null'], 'minimum': 0}},
         'required': ['see', 'look', 'revisit_after_s'], 'additionalProperties': False}, attend, silent=True)
