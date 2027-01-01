"""A room's feed keeps the reading rules of docs/DESIGN.md through recorded sessions, in real time.

Each session (tests/fixtures/feed_sessions/*.json) is played on the production page against the real history endpoint
over the session's synthetic store (tests/_feed_sessions.py): openings, replies, older pages, photos, width, height,
the phone keyboard, wheel, keys (a row growing under one) and touch, in the order a reader meets them. After every
event the rules it touches are checked (``Reader``), and a session reports every rule it broke with the feed's facts
before and after each event.

Two engines: Chromium and Playwright's WebKit. Neither anchors the feed's scroll (style.css gives every feed
``overflow-anchor: none``, as the macOS window's WKWebView has no scroll anchoring at all): the reading owner alone
holds the place, and each opening checks that the page's own style says so. Real input where the engine has it
(wheel, keys, mouse, Chromium's touch); WebKit has no touch input to drive, so a swipe there is the touch events and
the scroll a finger makes, written by the page only where the engine would scroll (a move nobody cancelled, on a feed
that scrolls). Uses the static server and the real history endpoint; never starts the runtime, never reads live data.
"""
from __future__ import annotations

import json
import math
import os

import pytest

from tests._feed_sessions import FACTS, INIT, REST, Reader, Stand, load, photo_url, sessions
from tests._phone_room_shared import VIEWPORT
from tests._shared import producer_evidence_dir
from tests.ui_chat_viewport_smoke import wait_drawer_closed

pytestmark = [pytest.mark.ui_browser]
ENGINES = ['chromium', 'webkit']

# Frames from ↓ until the feed stands at its retained end: one to handle the click, one to write the place. Sampled
# from before the press (``pressed``: the samples taken before its click), so the frames right after it are seen.
LATEST = """sel => {
    const feed = document.querySelector(sel), run = window.__latest = {gaps: [], pressed: null};
    feed.parentElement.addEventListener('click', () => { run.pressed = run.gaps.length; }, {capture: true, once: true});
    const tick = () => {
        run.gaps.push(Math.round(feed.scrollHeight - feed.scrollTop - feed.clientHeight));
        if (run.pressed === null ? run.gaps.length < 600 : run.gaps.length - run.pressed < 12) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
}"""
# Whether a photo's picture in the feed has its bytes (an image event's, or a wheel's that names one).
LOADED = ('([sel, src]) => [...document.querySelectorAll(sel + " img.chat-photo")]'
          '.some(img => img.getAttribute("src") === src && img.complete && img.naturalHeight)')
# A finger on WebKit, which Playwright cannot drive: the touch events on the feed and the scroll the finger makes, only
# where the engine would make it: a move no listener cancelled, on a feed that scrolls. Each step lands between frames,
# as an engine's touch scroll lands before a frame's callbacks; written inside a frame, a resize in the same frame (the
# phone composer folding) put the place of the frame before back, and 11 of 18 steps were lost. Returns the moves held.
TOUCH = """([sel, dy]) => new Promise(done => {
    const feed = document.querySelector(sel), rect = feed.getBoundingClientRect();
    const x = rect.left + rect.width * 0.6, y0 = rect.top + rect.height * (dy > 0 ? 0.7 : 0.3);
    const send = (type, y) => {
        const touches = type === 'touchend' ? [] : [{clientX: x, clientY: y, identifier: 1, target: feed}];
        const event = new Event(type, {bubbles: true, cancelable: true});
        Object.defineProperty(event, 'touches', {value: touches});
        Object.defineProperty(event, 'changedTouches', {value: [{clientX: x, clientY: y, identifier: 1, target: feed}]});
        return feed.dispatchEvent(event);
    };
    const steps = 18, held = {cancelled: 0, unscrollable: 0};
    let step = 0;
    send('touchstart', y0);
    const move = () => {
        step += 1;
        const go = send('touchmove', y0 - dy * step / steps);
        const scrolls = /auto|scroll|overlay/.test(getComputedStyle(feed).overflowY);
        if (!go) held.cancelled += 1;
        else if (!scrolls) held.unscrollable += 1;
        else feed.scrollTop += dy / steps;
        if (step < steps) setTimeout(move, 16);
        else { send('touchend', y0 - dy); done(held); }
    };
    setTimeout(move, 16);
})"""
# A key pressed from the place read, each frame of its page sampled after the app's own observers and before paint (an
# observer made in a frame's animation callback is delivered after the app's): where the line read stands, when the
# feed scrolls and when the app writes the feed's scroll itself (a scroll that write makes is no step of the key's).
# With `grow`, the row above the line grows that much from outside the app (no seam), in a task of its own right after
# the run's first scroll, while the engine still animates the key's page. KEY_DONE ends the sampling: times are ms after
# the keydown. A key's page is as tall as the feed shown above the composer, so each run records both heights as it
# starts.
KEY_FRAMES = """([sel, place, key, grow]) => {
    const feed = document.querySelector(sel), keyed = '[data-history-id], [data-client-message-id]';
    const rows = [...feed.querySelectorAll(keyed)].filter(node => {
        const bubble = node.closest('.chat-bubble');
        return !bubble || bubble === node || !bubble.matches(keyed);
    });
    const line = rows.find(node => (node.dataset.historyId || 'client:' + node.dataset.clientMessageId) === place);
    const above = line && rows[rows.indexOf(line) - 1];
    if (!above) return false;
    const run = window.__keyFrames = {feed, line, above, ys: [], scrolls: [], writes: [], pressedAt: null, grownAt: null};
    const growth = () => {
        const block = document.createElement('div');
        block.style.height = `${grow}px`;
        (above.querySelector('.message') || above).append(block);
        run.grownAt = performance.now();
    };
    feed.addEventListener('scroll', () => {
        if (run.done || run.pressedAt === null) return;
        run.scrolls.push(performance.now());
        if (grow && run.scrolls.length === 1) setTimeout(growth);
    }, {passive: true});
    const slot = Object.getOwnPropertyDescriptor(Element.prototype, 'scrollTop');
    const noted = write => function (...rest) {
        if (!run.done && run.pressedAt !== null) run.writes.push(performance.now());
        return write.apply(this, rest);
    };
    for (const name of ['scrollBy', 'scrollTo', 'scroll']) feed[name] = noted(Element.prototype[name]);
    Object.defineProperty(feed, 'scrollTop', {configurable: true, get: slot.get, set: noted(slot.set)});
    const probe = document.body.appendChild(document.createElement('div'));
    probe.style.cssText = 'position:fixed;left:0;top:0;width:1px;height:1px;opacity:0;pointer-events:none';
    const frame = () => {
        if (run.done) return probe.remove();
        const seen = new ResizeObserver(() => { seen.disconnect(); run.ys.push(line.getBoundingClientRect().top); });
        seen.observe(probe);
        requestAnimationFrame(frame);
    };
    const press = event => {
        if (event.key !== key) return;
        document.removeEventListener('keydown', press, true);
        run.pressedAt = performance.now();
        const composer = feed.parentElement.querySelector('#chat-input-area, .chat-input-area');
        run.start = {y: line.getBoundingClientRect().top, top: feed.scrollTop, feed: feed.clientHeight,
            composer: composer?.getClientRects().length ? composer.getBoundingClientRect().height : null};
        run.aboveHeight = above.getBoundingClientRect().height;
        requestAnimationFrame(frame);
    };
    document.addEventListener('keydown', press, true);
    return true;
}"""
KEY_DONE = """() => {
    const run = window.__keyFrames, since = time => time === null ? null : time - run.pressedAt;
    run.done = true;
    for (const name of ['scrollBy', 'scrollTo', 'scroll', 'scrollTop']) delete run.feed[name];
    return {start: run.start, end: {y: run.line.getBoundingClientRect().top, top: run.feed.scrollTop}, ys: run.ys,
        scrolls: run.scrolls.map(since), writes: run.writes.map(since), grownAt: since(run.grownAt),
        grown: run.above.getBoundingClientRect().height - run.aboveHeight};
}"""
# The app's own writes of the feed's scroll while a wheel turns: by what, and how many frames before it the wheel or the
# feed last moved. A write between a trackpad's steps leaves WebKit's page and screen at different places (bug 262287).
WHEEL_WRITES = """sel => {
    const feed = document.querySelector(sel), run = window.__wheelWrites = {feed, still: 0, writes: [], deltas: []};
    run.moved = event => {
        run.still = 0;
        if (event.type === 'wheel' && event.isTrusted) run.deltas.push([event.deltaMode, event.deltaY]);
    };
    for (const type of ['wheel', 'scroll']) feed.addEventListener(type, run.moved, {passive: true, capture: true});
    const frame = () => { run.still++; if (!run.done) requestAnimationFrame(frame); };
    requestAnimationFrame(frame);
    const slot = Object.getOwnPropertyDescriptor(Element.prototype, 'scrollTop');
    const noted = (name, write) => function (...rest) { run.writes.push([name, run.still]); return write.apply(this, rest); };
    for (const name of ['scrollBy', 'scrollTo', 'scroll']) feed[name] = noted(name, Element.prototype[name]);
    Object.defineProperty(feed, 'scrollTop', {configurable: true, get: slot.get, set: noted('scrollTop', slot.set)});
}"""
WHEEL_WRITES_DONE = """() => {
    const run = window.__wheelWrites;
    run.done = true;
    for (const type of ['wheel', 'scroll']) run.feed.removeEventListener(type, run.moved, {capture: true});
    for (const name of ['scrollBy', 'scrollTo', 'scroll', 'scrollTop']) delete run.feed[name];
    return {writes: run.writes, deltas: run.deltas};
}"""
# The reader's own scroll back to where a key started (a wheel's, so the app reads it as the reader's).
BACK = """([sel, top]) => {
    const feed = document.querySelector(sel);
    feed.dispatchEvent(new WheelEvent('wheel', {deltaY: -1}));
    feed.scrollTop = top;
}"""


def _require_browser():
    if os.environ.get('OUROBOROS_RUN_UI_SMOKE') != '1':
        pytest.skip('Set OUROBOROS_RUN_UI_SMOKE=1 to run the browser flow')
    return pytest.importorskip('playwright.sync_api')


class Player:
    """Plays one session's events on one page and hands each one's facts to the reader."""

    def __init__(self, page, stand: Stand, session: dict, engine: str):
        self.page, self.stand, self.session, self.engine = page, stand, session, engine
        self.reader = Reader(session)
        self.trace: list[dict] = []
        self.started = False
        self.phone = bool(session.get('phone'))
        self.receipted = 0  # the stand's receipts already handed to the reader

    def feed(self, room: str) -> str:
        if room == 'main':
            return '#chat-messages'
        return f'[id="panel-pchat-{self.stand.rooms[room]["project_id"]}"] .chat-messages'

    def facts(self, room: str, named: str = '', photo: str = ''):
        place = self.reader.place.get(room) or {}
        reply = self.stand.newest_reply(room) if room else ''
        read = (place.get('word') or {}).get('id')
        return self.page.evaluate(FACTS, [self.feed(room), place.get('id'), named, reply, photo, read]) if room else None

    def marked(self, room: str, unread: bool) -> bool:
        """Whether the room's row in the list comes to show (``unread``) or lose its unread mark, the row's own
        attribute (tests/_room_browser_shared.py ``_unread``), within the state poll's reach."""
        row = f'.nav-project-row[data-project-id="{self.stand.rooms[room]["project_id"]}"]'
        try:
            self.page.locator(f'{row}[data-unread]').wait_for(state='attached' if unread else 'detached', timeout=5000)
            return True
        except Exception:  # Playwright's TimeoutError: the mark did not come (or did not go)
            return False

    def read(self, room: str, after: dict | None) -> bool:
        """Whether the room shown has its read receipt at its revision: waited for when its newest reply shows (the
        client acknowledges after the paint), observed for a moment when it does not (an early receipt would show by
        then). A room not shown is held by every receipt the stand records (``Reader.receipts``), whenever it comes."""
        revision = self.stand.revision(room)
        for _ in range(30 if after and after.get('replyShown') else 5):
            if self.stand.seen.get(room, 0) >= revision:
                return True
            self.page.wait_for_timeout(100)
        return False

    def rest(self, room: str, held: bool = False):
        self.page.evaluate(REST, [self.feed(room), held])

    def play(self):
        for event in self.session['events']:
            photo = f'Photo {event["image"]}' if 'image' in event else ''
            before = self.facts(self.reader.room, photo=photo)
            seen = dict(self.stand.seen)
            problems = len(self.reader.problems)
            kind = next(iter(event))
            entry = {'event': event, 'before': _brief(before), 'step': kind}
            self.trace.append(entry)  # keep the attempted step even if an input/settle throws
            extra = getattr(self, f'_{kind}')(event)
            room = self.reader.room
            after = self.facts(room, (extra or {}).get('named', ''), photo)
            # A room with something unread is read once its reader is shown its newest reply, and not before: checked
            # where that can change (an opening, a reply here, ↓, a held read let go). A read room stays read, and
            # its row in the list keeps the unread mark exactly while the room is not read.
            if (kind in ('open', 'latest', 'release') or event.get('arrive') == room) \
                    and seen.get(room, 0) < self.stand.revision(room):
                extra = {**(extra or {}), 'read': self.read(room, after)}
                if room != 'main':
                    extra['marked'] = self.marked(room, not extra['read'])
            if event.get('buried_unread'):
                extra = {**(extra or {}), 'buried_revision': self.stand.revision(room)}
            # A reply in a Project room not shown marks its row; no receipt reaches it while it is away (below).
            away = event.get('arrive')
            if away and away not in (room, 'main') and event.get('role') != 'owner':
                extra = {**(extra or {}), 'away': {'room': away, 'marked': self.marked(away, True)}}
            # Every received write keeps its own view at dispatch, independent of arrival order or navigation.
            receipts = self._take_receipts()
            if receipts:
                extra = {**(extra or {}), 'receipts': receipts}
            if kind == 'wheel' and 'image' in event:
                # The engine can combine steps. Check the pixels delivered to the feed separately from the
                # distance Reader checks against the full gesture, even when a step never arrived.
                deltas = extra['deltas']  # DOM_DELTA_PIXEL is 0. Never add lines or pages to pixels.
                delivered = sum(dy for mode, dy in deltas if mode == 0)
                complete = all(mode == 0 for mode, _ in deltas) and abs(delivered - event['wheel']) <= 0.5
                self.reader.note('wheel: the feed receives the full gesture', complete, after,
                                 f"received {delivered}px of {event['wheel']}px; [mode, deltaY]: {deltas}")
            self.reader.check(event, before, after, extra)
            entry.update(step='done', extra=extra, after=_brief(after), problems=self.reader.problems[problems:])

    def _take_receipts(self):
        receipts = self.stand.receipts_since(self.receipted)
        self.receipted += len(receipts)
        return receipts

    def finish_receipts(self):
        # The last screenshot can trigger a write. Observe the tail only after the stand joined its admitted handlers.
        late, start = self._take_receipts(), len(self.reader.problems)
        self.reader.receipts(late, None)
        self.trace.append({'step': 'after browser and stand close', 'receipts': late,
                           'problems': self.reader.problems[start:]})

    # -- events ------------------------------------------------------------------------------------------------
    def _open(self, event):
        room = event['open']
        if not self.started:
            self.started = True
            self.page.goto(self.stand.url + '/', wait_until='domcontentloaded')
            self.page.wait_for_function('() => window.__feedOpen && window.__feedOpen()')
            self.page.locator('#chat-messages[data-history-hydrated="true"]').wait_for(state='attached')
            if 'main' in self.session['rooms']:
                self.rest('main')
                if room != 'main':  # the app's start showed Main first: it was opened at its newest message
                    self.reader.room = 'main'
                    self.reader.check({'open': 'main'}, None, self.facts('main'))
        if room == 'main':
            if self.reader.room and self.reader.room != 'main':
                self.page.locator('#project-panel-close').click()
                self.page.wait_for_function("() => !document.querySelector('#project-panel.open')")
        else:
            row = f'.nav-project-row[data-project-id="{self.stand.rooms[room]["project_id"]}"]'
            hold = self.stand.hold('any', room) if event.get('hold_open_history') else None
            if self.phone:
                # Playwright's :visible does not exclude Main lying underneath an open Project.
                shown = '#project-panel.open' if self.reader.room not in ('', 'main') else '#page-chat'
                toggle = f'{shown} .chat-toolbar-row [data-mobile-nav-toggle]:visible'
                self.trace[-1]['step'] = f'open drawer via {toggle}'
                self.page.locator(toggle).click()
                self.trace[-1]['step'] = 'wait for drawer to open'
                self.page.wait_for_function("() => window.__ouroLayers?.top() === 'drawer'")
                self.trace[-1]['step'] = f'click drawer row {row}'
                self.page.locator(row).click()
                self.trace[-1]['step'] = 'wait for drawer to close'
                wait_drawer_closed(self.page)
            else:
                self.trace[-1]['step'] = f'open docked row {row}'
                self.page.locator(row).evaluate('el => el.click()')
            if hold:
                self.trace[-1]['step'] = f'wait for {room} history request with its response held'
                assert hold['started'].wait(5), f'{room} did not ask for its held opening history'
                self.stand.release()
            self.trace[-1]['step'] = f'wait for {room} history and outgoing room handover'
            self.page.locator(f'{self.feed(room)}[data-history-hydrated="true"]').wait_for(state='attached')
            self.page.wait_for_function("() => !document.querySelector('.chat-instance-panel[data-leaving]')")
        # One owner of the place: the feed as the page styles it, nothing injected, leaves no line to the engine's
        # scroll anchoring (an engine without the property has none to leave).
        anchoring = self.page.locator(self.feed(room)).evaluate(
            "el => CSS.supports('overflow-anchor', 'none') ? getComputedStyle(el).overflowAnchor : 'none'")
        assert anchoring == 'none', f"{room} in {self.engine}: the feed's overflow-anchor is {anchoring}, a second owner"
        self.reader.room = room
        self.rest(room)
        # An unread room's opening lands on its newest arrival (DESIGN "Unread").
        return {'named': self.stand.newest_reply(room)} if self.session['rooms'][room].get('unread') else None

    def _arrive(self, event):
        room = event['arrive']
        frame = self.stand.arrive(room, count=event.get('words', 40), role=event.get('role', 'assistant'),
                                  before_publish=lambda target: self.page.evaluate('target => window.__feedExpect(target)', target))
        self.page.evaluate('frame => window.__feedPush(frame)', frame)
        self.page.evaluate("() => window.__feedPush({type: 'projects_changed'})")
        if room == self.reader.room:
            self.page.wait_for_function('([sel, text]) => document.querySelector(sel)?.textContent.includes(text)',
                                        arg=[self.feed(room), frame['content'][:60]])
        self.rest(self.reader.room)
        return {'text': frame['content'][:40]}

    def _box(self):
        box = self.page.locator(self.feed(self.reader.room)).bounding_box()
        return box['x'] + box['width'] * 0.6, box['y'] + box['height'] * 0.5

    def _wheel(self, event):
        x, y = self._box()
        self.page.mouse.move(x, y)
        steps = max(1, event.get('steps', abs(event['wheel']) // 300))
        # A photo the wheel names arrives while it moves: its bytes go after step ``at``, and ``loaded`` is the first
        # step taken with its picture in (the reader requires one).
        photo, release, loaded = event.get('image'), event.get('at', 1), None
        src = [self.feed(self.reader.room), photo_url(photo)] if photo else None
        if photo:
            self.page.evaluate(WHEEL_WRITES, src[0])
        for step in range(1, steps + 1):
            if photo and step > release and loaded is None and self.page.evaluate(LOADED, src):
                loaded = step
            self.page.mouse.wheel(0, event['wheel'] / steps)
            if photo and step == release:
                self.stand.release_photo(photo)
            self.page.wait_for_timeout(event.get('every', 40))
        if photo:
            self.page.wait_for_function(LOADED, arg=src)
        self.rest(self.reader.room)
        if photo:
            return {'loaded_at_step': loaded, 'steps': steps, **self.page.evaluate(WHEEL_WRITES_DONE)}

    def _swipe(self, event):
        dy = event['swipe']
        if self.engine == 'chromium':
            x, y = self._box()
            cdp = self.page.context.new_cdp_session(self.page)
            try:
                y0 = y + (120 if dy > 0 else -120)
                for i in range(19):
                    cdp.send('Input.dispatchTouchEvent', {'type': 'touchStart' if i == 0 else 'touchMove',
                                                          'touchPoints': [{'x': x, 'y': y0 - dy * i / 18, 'id': 1}]})
                    self.page.wait_for_timeout(12)
                # The finger rests before it lifts, so the drag ends where it stops, as the page-event swipe does: a
                # fling would add a length set by the timing of the moves under load (144-496 px seen), not the gesture.
                self.page.wait_for_timeout(150)
                cdp.send('Input.dispatchTouchEvent', {'type': 'touchEnd', 'touchPoints': []})
            finally:
                cdp.detach()
        else:
            held = self.page.evaluate(TOUCH, [self.feed(self.reader.room), dy])
        self.rest(self.reader.room)
        return {'touch': 'cdp'} if self.engine == 'chromium' else {'touch': 'page events', 'held back': held}

    def _key(self, event):
        # Keys scroll the room the reader last pressed in: a press on the text being read, as the owner does.
        x, y = self._box()
        self.page.mouse.click(x, y)
        if 'grow' in event:
            return self._key_and_growth(event)
        self.page.keyboard.press(event['key'])
        self.rest(self.reader.room)

    def _key_and_growth(self, event):
        """The same key from the same place three times, each frame sampled (KEY_FRAMES): twice alone, the matched
        controls, then with the row above the line read growing under it; between them the reader scrolls back to where
        the key started."""
        sel, place = self.feed(self.reader.room), self.reader.place[self.reader.room]['id']
        start = self.page.evaluate('sel => document.querySelector(sel).scrollTop', sel)
        pair = {}
        for name, grow in (('alone', 0), ('again', 0), ('grown', event['grow'])):
            if name != 'alone':
                self.page.evaluate(BACK, [sel, start])
                self.rest(self.reader.room)
            assert self.page.evaluate(KEY_FRAMES, [sel, place, event['key'], grow]), \
                f'no row above {place} to grow (a fixture error)'
            self.page.keyboard.press(event['key'])
            self.rest(self.reader.room)
            pair[name] = self.page.evaluate(KEY_DONE)
        return {'key_pair': pair}

    def _image(self, event):
        self.stand.release_photo(event['image'])
        self.page.wait_for_function(LOADED, arg=[self.feed(self.reader.room), photo_url(event['image'])])
        self.rest(self.reader.room)

    def _viewport(self, event):
        width, height = event['viewport']
        self.page.set_viewport_size({'width': width, 'height': height})
        self.rest(self.reader.room)

    def _drag(self, event):
        """A handle dragged one step per displayed frame: the Project panel's edge, or the sidebar's beside Main."""
        handle = ('#primary-sidebar .resize-handle-right' if self.reader.room == 'main'
                  else '#project-panel.open .resize-handle-left')
        box = self.page.locator(handle).bounding_box()
        x, y = box['x'] + box['width'] / 2, box['y'] + box['height'] / 2
        self.page.mouse.move(x, y)
        self.page.mouse.down()
        steps = event.get('steps', 24)
        for step in range(1, steps + 1):
            self.page.mouse.move(x + event['drag'] * step / steps, y)
            self.page.wait_for_timeout(16)
        self.page.mouse.up()
        self.rest(self.reader.room)

    def _keyboard(self, event):
        field = self.page.locator(f'{self.feed(self.reader.room)} ~ .chat-input-area textarea').first
        if event['keyboard']:
            field.focus()
            self.page.evaluate('h => window.__viewport(h)', event['keyboard'])
            self.page.wait_for_function("() => document.body.classList.contains('keyboard-open')")
        else:
            self.page.evaluate('h => window.__viewport(h)', self.page.viewport_size['height'])
            field.blur()
            self.page.wait_for_function("() => !document.body.classList.contains('keyboard-open')")
        self.rest(self.reader.room)

    def _older(self, event):
        """One older page read at the reading edge: the passage read when it lands is held to stay."""
        hold = self.stand.hold('older', self.reader.room)
        feed = self.page.locator(self.feed(self.reader.room))
        start = feed.evaluate('el => el.scrollTop')
        step = 800
        x, y = self._box()
        self.page.mouse.move(x, y)
        # The same saved rows can wrap taller on another engine or font. Allow
        # enough real wheel steps to reach the edge and send a gesture there.
        for _ in range(max(40, math.ceil(start / step) + 2)):
            if hold['caught']:
                break
            self.page.mouse.wheel(0, -step)
            self.page.wait_for_timeout(80)
        # The last wheel's animation frame can still be deciding the read. As for a held opening,
        # require the server to have received the request for this room before examining the passage.
        assert hold['started'].wait(5), (
            f"the reading edge read no older page (scrollTop {start} to {feed.evaluate('el => el.scrollTop')})")
        self.rest(self.reader.room, held=True)
        self.reader.settle(self.reader.room, self.facts(self.reader.room))
        self.stand.release()
        self.rest(self.reader.room)
        return {'page': hold['caught']['kind']}  # which history read landed ('read' is the read receipt)

    def _quote(self, event):
        """The owner presses a reply's quote: its room lands on the row it quotes."""
        quote = self.stand.quotes[event['quote']]
        bubble = self.page.locator(f'{self.feed(self.reader.room)} .chat-bubble', has_text=quote['text'][:60])
        bubble.locator('.chat-quote-main').click()
        self.page.wait_for_function('([sel, text]) => document.querySelector(sel)?.textContent.includes(text)',
                                    arg=[self.feed(self.reader.room), quote['target'][:60]])
        self.rest(self.reader.room)
        return {'named': quote['target'][:60]}

    def _hold(self, event):
        self.stand.hold(event['hold'])

    def _release(self, event):
        self.stand.release()
        self.rest(self.reader.room)

    def _latest(self, event):
        held = any(not h['caught'] or not h['event'].is_set() for h in self.stand.holds)
        button = self.page.locator(f'{self.feed(self.reader.room)} ~ .chat-input-area .chat-scroll-bottom-btn')
        box = button.bounding_box()
        self.page.evaluate(LATEST, self.feed(self.reader.room))
        self.page.mouse.click(box['x'] + box['width'] / 2, box['y'] + box['height'] / 2)
        self.page.wait_for_function('() => window.__latest.pressed !== null'
                                    ' && window.__latest.gaps.length - window.__latest.pressed >= 12')
        run = self.page.evaluate('() => window.__latest')
        gaps = run['gaps'][run['pressed']:]
        frames = next((i for i, gap in enumerate(gaps) if gap <= 2), None)
        self.rest(self.reader.room, held=held)
        return {'gaps': gaps, 'frames': frames, 'held': held}

    def _pause(self, event):
        self.page.wait_for_timeout(event['pause'])
        self.rest(self.reader.room)


def _brief(facts):
    if not facts:
        return None
    return {key: facts.get(key) for key in ('scrollTop', 'scrollHeight', 'clientHeight', 'gap', 'band', 'first',
                                            'place', 'word', 'wordThen', 'named', 'picture', 'replyView', 'newest',
                                            'rows', 'latest', 'reads')}


@pytest.mark.parametrize('engine', ENGINES)
@pytest.mark.parametrize('name', sessions())
def test_a_recorded_session_keeps_the_reading_rules(name, engine, tmp_path):
    playwright = _require_browser()
    session = load(name)
    data = tmp_path / 'data'
    data.mkdir()
    evidence = producer_evidence_dir(tmp_path / 'evidence', 'feed-sessions') / f'{name}-{engine}'
    stand = Stand(session, data)
    player = None
    try:
        with playwright.sync_playwright() as pw:
            browser = getattr(pw, engine).launch(headless=True)
            try:
                width, height = session.get('viewport', [1280, 860])
                phone = bool(session.get('phone'))
                context = browser.new_context(viewport={'width': width, 'height': height}, has_touch=phone,
                                              is_mobile=phone and engine == 'chromium')
                page = context.new_page()
                page.set_default_timeout(15_000)
                errors = []
                page.on('pageerror', lambda error: errors.append(str(error)[:300]))
                targets = {project: {revision: ts} for project, revision, ts in
                           (stand.receipt_target(room) for room in stand.rooms if room != 'main')}
                page.add_init_script(f'{INIT}({json.dumps(targets)});')
                if phone:
                    page.add_init_script(VIEWPORT)
                    # The stand-in viewport starts at the height of the laid-out page, not of the document's first
                    # moment (a phone page is laid out at its meta viewport's width only once that is parsed).
                    page.add_init_script("addEventListener('DOMContentLoaded', () => window.__viewport(innerHeight))")
                player = Player(page, stand, session, engine)
                try:
                    player.play()
                finally:
                    page.screenshot(path=str(evidence.with_suffix('.png')))
            finally:
                browser.close()
    finally:
        stand.close()
        if player is not None:
            player.finish_receipts()
            evidence.with_suffix('.json').write_text(json.dumps(player.trace, indent=1), encoding='utf-8')
    assert not errors, errors
    assert not player.reader.problems, '\n'.join([f'{name} in {engine}: {len(player.reader.problems)} broken rules',
                                                  *player.reader.problems, f'trace: {evidence.with_suffix(".json")}'])
