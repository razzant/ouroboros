"""Recorded feed sessions and the stand they are played on (tests/test_feed_session_replay_browser.py).

A session (``tests/fixtures/feed_sessions/*.json``) is what reaches a room's feed over time: the rooms' saved rows,
then its events in order: openings, replies arriving, history reads held and released, photos loading, the window's
width and height, the phone keyboard, wheel, keys and touch. Its rows are synthetic, never live data. ``rooms`` maps
``main`` or a Project's key to its ``rows`` (``Stand.rows``) and ``unread``; each event names one action and its
value: ``open``, ``arrive`` (``words``, ``role``), ``wheel`` / ``swipe`` (px, + toward the end; a wheel turns in
``steps`` ``every`` ms, and the photo it names, ``image``, arrives after its step ``at``), ``key``, ``image``,
``viewport`` ([w, h]), ``drag`` (a handle, px), ``keyboard`` (visible height, null: down), ``older``, ``quote``,
``hold`` (``latest`` | ``older`` | ``after``), ``release``, ``latest`` (↓), ``pause`` (ms); ``expect`` (``following`` |
``reading``) names what the reader is doing after it when the rules alone do not say.
On a Project opening, ``hold_open_history`` delays the history response to test what the page marks before it lands.
``reply_in_view`` says whether an entire line of the newest reply should be readable after the step; ``reads_words``
that the read band's top then crosses a line of text (the words read are the place); ``buried_unread``
requires its row to be outside the read band and that Project revision to remain uncredited, including late receipts.
An ``image`` event's ``grows_up`` requires the case of a picture growing up out of view before the photo's bytes are let
go: the reader reads (not follows) the picture's own row, the picture loads across the band's top and the row after it
starts inside the band; the bytes then grow it.

The stand serves the production page (``web/index.html``, no runtime) and answers each ``/api/chat/history`` read with
the real endpoint over a dialogue store built from the session, so cursors, coverage and the newest arrival are the
server's own; the shell's other reads get quiet answers, the socket is a stand-in the player pushes frames into, and a
photo's bytes wait for the session's ``image`` event (or the wheel's that names it). The page samples a Project's view
when it dispatches a read write; the stand keeps that sample when delivery advances the room's cursor. A room can change
between dispatch, delivery and the settled frame. Time is real: no fake clock, no replaced animation frames.

After every event the player reads the feed (``FACTS``) and ``Reader`` checks the rules of docs/DESIGN.md the event
touches: a room first opens at its newest message, an unread one on its newest arrival, and is read once its newest
reply is shown, never before (a room not shown is never read while another is, so a reply there leaves it unread and
marked in the list; a read room loses the mark); a return finds it as left; a quote lands on its row; the live edge
follows replies while a passage being read stays put through replies, older pages, photos, width, height and the
keyboard (the words read where the band's top crosses a line of text, however a width wraps it; else the row at the
band's top); a late picture grows away from the place read (up out of view when it starts above the band, so its bottom
and the passage after it stay; down when read); a gesture moves the text by its own way, as far as it went, and
exactly so when a picture above the passage arrives while the wheel moves it; ↓ reaches the retained end at once. The
checks hold for every engine: the feed opts out of the engine's scroll anchoring (style.css), so the page holds the place
itself whether an engine anchors or not.
"""
from __future__ import annotations

import hashlib
import json
import struct
import threading
import zlib
from datetime import datetime, timedelta, timezone
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / 'web'
SESSIONS = Path(__file__).resolve().parent / 'fixtures' / 'feed_sessions'
START = datetime(2026, 11, 1, 9, 0, tzinfo=timezone.utc)
WORDS = ('the', 'reply', 'reads', 'history', 'passage', 'owner', 'room', 'feed', 'width', 'keeps', 'place', 'newest',
         'message', 'older', 'page', 'lands', 'while', 'reading', 'scrolls', 'wheel', 'photo', 'below', 'above', 'line')
TOLERANCE = 2  # px: a passage that stays may move by subpixel rounding, never by a line
READER_MOVES = ('open', 'wheel', 'swipe', 'key', 'quote', 'latest')  # what the reader moves to reads anew
WHEEL_REST_FRAMES = 6  # frames: a feed still this long is past its wheel (the page itself waits for twelve)
LIVE_EDGE = 48  # px: a gesture toward the end that stops this close to it follows (chat_reading_position.js nearBottom)
PHOTO_HOLD = 120  # s: a held photo's bytes wait at most this long for its event (its picture is checked to wait)
RECEIPT_VIEW_HEADER = 'X-Feed-Receipt-View'


def sessions() -> list[str]:
    """Every recorded session, by its file's stem, in a stable order (shards agree on node ids)."""
    return sorted(path.stem for path in SESSIONS.glob('*.json'))


def load(name: str) -> dict:
    return json.loads((SESSIONS / f'{name}.json').read_text(encoding='utf-8'))


def words(seed: int, count: int) -> str:
    """Deterministic prose of ``count`` words: a row's height is the same in every run and engine."""
    state, out = seed * 2654435761 % 2**32, []
    for _ in range(count):
        state = (state * 1103515245 + 12345) % 2**31
        out.append(WORDS[state % len(WORDS)])
    return ' '.join(out).capitalize() + '.'


def png(width: int, height: int) -> bytes:
    """A solid image of the given size, so loading it changes the layout by exactly its height."""
    row = b'\x00' + b'\x80\x90\xa0' * width
    chunk = lambda kind, data: (struct.pack('>I', len(data)) + kind + data  # noqa: E731
                                + struct.pack('>I', zlib.crc32(kind + data) & 0xffffffff))
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(row * height)) + chunk(b'IEND', b''))


def photo_url(key: str) -> str:
    return f'/api/tasks/feed-photos/artifacts/chat-media-{hashlib.sha256(key.encode()).hexdigest()}.png'


class _FeedServer(ThreadingHTTPServer):
    # server_close joins admitted requests, including a preferences POST that
    # was still being handled when the browser closed.
    daemon_threads = False


class Stand:
    """One session's server: the page, the real history endpoint over the session's store, held reads and photos."""

    def __init__(self, session: dict, data_dir: Path):
        from starlette.applications import Starlette
        from starlette.routing import Route
        from starlette.testclient import TestClient

        from ouroboros.gateway.history import make_chat_history_endpoint

        self.session, self.data = session, data_dir
        self.rooms: dict[str, dict] = {}  # session room key -> {chat_id, project_id}
        self.minute = 0
        self.main_revision = 1
        self.seen: dict[str, int] = {}
        self.receipts: list[dict] = []  # every receipt that reads a Project room further, as it arrives
        self.photos: dict[str, threading.Event] = {}  # photo -> set once its bytes may be served
        self.stored: dict[str, list[dict]] = {}  # room -> its rows as stored, oldest first
        self.quotes: dict[str, dict] = {}  # reply -> {'text': its words, 'target': the words of the row it quotes}
        self.holds: list[dict] = []
        self.reads: list[dict] = []
        self.photo_heights: dict[str, int] = {}
        self.lock = threading.Lock()
        self._seed()
        self.history = TestClient(Starlette(routes=[Route('/api/chat/history', make_chat_history_endpoint(data_dir))]))
        self.server = _FeedServer(('127.0.0.1', 0), partial(_Handler, stand=self, directory=str(WEB)))
        self.url = f'http://127.0.0.1:{self.server.server_port}'
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    # -- the store ----------------------------------------------------------------------------------------------
    def _seed(self):
        from ouroboros.projects_registry import create_project

        for key, room in self.session['rooms'].items():
            if key == 'main':
                self.rooms[key] = {'chat_id': 1, 'project_id': ''}
            else:
                project = create_project(self.data, f'feed-{key}', name=room.get('name') or f'Room {key}')
                self.rooms[key] = {'chat_id': project['chat_id'], 'project_id': project['id']}
            for spec in room.get('rows', []):
                for row in self.rows(key, spec):
                    self.append(key, row)
            revision = self.revise(key)
            # A read room was read to its newest message; an unread one was read before its last arrival.
            self.seen[key] = revision - (1 if room.get('unread') else 0)

    def rows(self, key: str, spec: dict) -> list[dict]:
        """A row spec's rows: ``count`` replies (or the owner's, ``role``) of ``words`` [low, high], each ending with an
        inline Markdown link of the text ``link`` when given (one long mixed paragraph); a ``photo`` of ``height`` px whose
        bytes wait for its ``image`` event; a ``reply`` quoting the room's row number ``to``."""
        if 'photo' in spec:
            self.photos[spec['photo']] = threading.Event()
            self.photo_heights[spec['photo']] = spec.get('height', 360)
            return [{'type': 'photo', 'text': f'Photo {spec["photo"]}', 'caption': f'Photo {spec["photo"]}',
                     'mime': 'image/png', 'task_id': 'feed-photos', 'download_url': photo_url(spec['photo']),
                     'direction': 'out'}]
        if 'reply' in spec:
            from ouroboros.chat_references import reference_from_row

            target = self.stored[key][spec['to'] - 1]
            text = words(20_000 + self.minute, spec.get('words', [30, 30])[0])
            self.quotes[spec['reply']] = {'text': text, 'target': target['text']}
            return [{'direction': 'out', 'text': text, 'reply_to': reference_from_row(target)}]
        low, high = spec.get('words', [24, 80])
        direction = 'in' if spec.get('role') == 'owner' else 'out'
        link = f' [{spec["link"]}](https://example.invalid/source)' if spec.get('link') else ''
        return [{'direction': direction, 'text': words(self.minute + index, low + (index * 37) % (high - low + 1)) + link}
                for index in range(spec.get('count', 1))]

    def _next_timestamp(self) -> str:
        return (START + timedelta(minutes=self.minute + 1)).strftime('%Y-%m-%dT%H:%M:%SZ')

    def append(self, key: str, row: dict) -> dict:
        from ouroboros import dialogue_store

        stored = {'ts': self._next_timestamp(), 'chat_id': self.rooms[key]['chat_id'], **row}
        self.minute += 1
        dialogue_store.append(self.data, 'chat', stored)
        self.stored.setdefault(key, []).append(stored)
        return stored

    def _newest_reply_row(self, key: str) -> dict:
        return next((row for row in reversed(self.stored.get(key, []))
                     if row['direction'] == 'out' and row.get('type') != 'photo'), {})

    def newest_reply(self, key: str) -> str:
        """The room's newest arrival that is not the owner's: what reading the room means (DESIGN "Unread")."""
        return self._newest_reply_row(key).get('text', '')

    def receipt_target(self, key: str) -> tuple[str, int, str]:
        return (self.rooms[key]['project_id'], self.revision(key), self._newest_reply_row(key).get('ts', ''))

    def revision(self, key: str) -> int:
        """The room's visible revision now: what its read receipt (``seen``, written by the page) has to reach."""
        if key == 'main':
            return self.main_revision
        from ouroboros.projects_registry import get_project

        return int(get_project(self.data, self.rooms[key]['project_id'])['visible_revision'])

    def revise(self, key: str) -> int:
        """The room's visible revision after its rows changed: what the shell's state read reports."""
        from tests._dialogue import advance_room_revision

        if key == 'main':
            self.main_revision += 1
            return self.main_revision
        return int(advance_room_revision(self.data, project_id=self.rooms[key]['project_id'])['visible_revision'])

    def arrive(self, key: str, *, count: int = 40, role: str = 'assistant', before_publish=None) -> dict:
        """A reply stored in the room and its live frame, as the bus stores and broadcasts it: a reply carries no
        client id (the row and the frame share role, words and time); an owner's message from another tab does."""
        owner = role == 'owner'
        identity = {'client_message_id': f'feed-owner-{self.minute + 1}'} if owner else {}
        target = None
        if not owner and key != 'main' and before_publish is not None:
            # The regular HTTP poll may deliver this reply before the synthetic socket does.
            # Tell the page which row to witness before either history or state can expose it.
            target = (self.rooms[key]['project_id'], self.revision(key) + 1, self._next_timestamp())
            before_publish(target)
        row = self.append(key, {'direction': 'in' if owner else 'out', 'text': words(10_000 + self.minute, count),
                                **identity})
        if not owner:  # the owner's own message is nothing unread (DESIGN "Unread")
            revision = self.revise(key)
            if target is not None:
                assert (revision, row['ts']) == target[1:], 'receipt target differs from the published reply'
        return {'type': 'chat', 'role': 'user' if owner else 'assistant', 'content': row['text'], 'markdown': False,
                'is_progress': False, 'ts': row['ts'], 'task_id': '', 'chat_id': row['chat_id'], **identity,
                **({'sender_session_id': 'another-tab'} if owner else {})}

    # -- what the shell reads -----------------------------------------------------------------------------------
    def projects(self) -> list[dict]:
        from ouroboros.projects_registry import list_projects

        return list_projects(self.data)

    def state(self) -> dict:
        rows = self.projects()
        return {'supervisor_ready': True, 'active_chat_activities': [], 'active_direct_turns': [], 'projects': rows,
                'project_chat_ids': [row['chat_id'] for row in rows], 'main_visible_revision': self.main_revision}

    def preferences(self, written: dict | None = None, view: dict | None = None) -> dict:
        with self.lock:
            for project_id, value in ((written or {}).get('project_seen_revision') or {}).items():
                key = next((k for k, room in self.rooms.items() if room['project_id'] == project_id), None)
                if key and int(value) > self.seen.get(key, 0):
                    self.receipts.append({'room': key, 'seen': int(value), 'view': (view or {}).get(project_id)})
                if key:
                    self.seen[key] = max(self.seen.get(key, 0), int(value))
            if isinstance((written or {}).get('main_seen_revision'), int) and 'main' in self.rooms:
                self.seen['main'] = max(self.seen.get('main', 0), written['main_seen_revision'])
            return {'project_seen_revision': {room['project_id']: self.seen.get(key, 0)
                                              for key, room in self.rooms.items() if room['project_id']},
                    'main_seen_revision': self.seen.get('main', self.main_revision)}

    def receipts_since(self, start: int) -> list[dict]:
        with self.lock:
            return self.receipts[start:]

    def read_history(self, query: str) -> tuple[int, bytes]:
        params = parse_qs(query)
        cursor = (params.get('cursor') or [''])[0]
        kind = 'around' if params.get('around') else _cursor_kind(cursor)
        read = {'kind': kind, 'chat_id': int((params.get('chat_id') or ['1'])[0]), 'cursor': cursor}
        with self.lock:
            self.reads.append(read)
            hold = next((h for h in self.holds if not h['caught'] and h['kind'] in (kind, 'any')
                         and h['chat_id'] in (None, read['chat_id'])), None)
            if hold:
                hold['caught'] = read
                hold['started'].set()
        if hold:
            hold['event'].wait(30)
        with self.lock:
            response = self.history.get(f'/api/chat/history?{query}')
        return response.status_code, response.content

    def hold(self, kind: str, room: str | None = None) -> dict:
        hold = {'kind': kind, 'chat_id': self.rooms[room]['chat_id'] if room else None,
                'caught': None, 'started': threading.Event(), 'event': threading.Event()}
        with self.lock:
            self.holds.append(hold)
        return hold

    def release(self):
        with self.lock:
            holds, self.holds = self.holds, []
        for hold in holds:
            hold['event'].set()

    def release_photo(self, name: str):
        self.photos[name].set()

    def close(self):
        self.release()
        for photo in self.photos.values():
            photo.set()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        self.history.close()


def _cursor_kind(cursor: str) -> str:
    """What a read asks for, from its cursor (opaque to the client; read with the server's own reader, plain or packed).

    A cursor the server cannot read is recorded as ``unreadable``: it is never taken for an older page."""
    if not cursor:
        return 'latest'
    from ouroboros.gateway.history_paging import _unpack_cursor
    try:
        decoded = _unpack_cursor(cursor)
    except (ValueError, TypeError, RecursionError, zlib.error):
        return 'unreadable'
    if decoded['kind'] == 'page':
        return 'latest' if decoded.get('recent') else 'older'
    return str(decoded['kind'])


class _Handler(SimpleHTTPRequestHandler):
    timeout = 5  # bounded socket I/O for this stand; held fixture data have their own events

    def __init__(self, *args, stand: Stand, **kwargs):
        self.stand = stand
        super().__init__(*args, **kwargs)

    def log_message(self, *_):
        pass

    def _json(self, body, status=200):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802 - the stdlib's handler names
        url = urlsplit(self.path)
        if url.path == '/api/chat/history':
            status, body = self.stand.read_history(url.query)
            return self._json(body, status)
        if url.path.startswith('/api/tasks/feed-photos/artifacts/'):
            name = next((n for n in self.stand.photos if photo_url(n) == url.path), None)
            if name is None:
                return self._json({'error': 'not found'}, 404)
            self.stand.photos[name].wait(PHOTO_HOLD)
            data = png(640, self.stand.photo_heights[name])
            self.send_response(200)
            self.send_header('Content-Type', 'image/png')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            return self.wfile.write(data)
        if url.path == '/api/state':
            return self._json(self.stand.state())
        if url.path == '/api/projects':
            wanted = parse_qs(url.query).get('id')
            return self._json({'projects': [row for row in self.stand.projects() if not wanted or row['id'] == wanted[0]]})
        if url.path == '/api/ui/preferences':
            return self._json(self.stand.preferences())
        if url.path == '/api/onboarding':  # a configured install: no setup overlay
            self.send_response(204)
            return self.end_headers()
        if url.path.startswith('/api/'):
            return self._json({})
        self.path = url.path.removeprefix('/static') or '/'
        return super().do_GET()

    def do_POST(self):  # noqa: N802
        url = urlsplit(self.path)
        length = int(self.headers.get('Content-Length') or 0)
        try:
            body = json.loads(self.rfile.read(length) or b'{}')
        except ValueError:
            body = {}
        if url.path == '/api/ui/preferences':
            try:
                view = json.loads(self.headers.get(RECEIPT_VIEW_HEADER, '{}'))
            except ValueError:
                view = {}
            return self._json(self.stand.preferences(body if isinstance(body, dict) else {},
                                                     view if isinstance(view, dict) else {}))
        return self._json({'ok': True})


# Measure what the reader sees from the stand's own DOM observations. The frosted edge and the composer can
# cover the feed; Main uses an id for its composer, a Project uses a class. Do not call the product's readBand.
READ_BAND = """feed => {
    const root = feed.parentElement, box = feed.getBoundingClientRect();
    const header = root.querySelector('.chat-page-header')
        || root.closest('.project-panel')?.querySelector('.project-panel-bar');
    const composer = root.querySelector('#chat-input-area, .chat-input-area');
    let top = Math.max(0, box.top), bottom = Math.min(innerHeight, box.bottom);
    if (header?.getClientRects().length) {
        const bounds = header.getBoundingClientRect();
        const tint = header.querySelector(':scope > .room-edge[data-edge="tint"]');
        const drawnBottom = tint?.getClientRects().length ? tint.getBoundingClientRect().bottom : NaN;
        const scale = header.offsetHeight > 0 && bounds.height > 0 ? bounds.height / header.offsetHeight : 1;
        const edgeBottom = Number.isFinite(drawnBottom) ? drawnBottom : bounds.bottom
            + (parseFloat(getComputedStyle(header).getPropertyValue('--edge-reach')) || 0) * scale;
        top = Math.max(top, bounds.bottom, edgeBottom);
    }
    if (composer?.getClientRects().length) bottom = Math.min(bottom, composer.getBoundingClientRect().top);
    return {top, bottom, height: bottom - top, left: Math.max(0, box.left), right: Math.min(innerWidth, box.right)};
}"""

# Measure the same visible character in the same message after a width change. The time can be all that still
# shows of a message whose earlier lines wrap behind the header (DESIGN "Resizing").
READING_LINE = """root => {
    const band = (READ_BAND), before = band(root);
    const visible = (box, area) => box.width && box.height && box.bottom > area.top && box.top < area.bottom
        && box.right > area.left && box.left < area.right;
    const glyph = document.createRange();
    for (const row of root.querySelectorAll('.chat-bubble[data-history-id]')) {
        if (!visible(row.getBoundingClientRect(), before)) continue;
        const id = row.dataset.historyId, words = document.createTreeWalker(row, NodeFilter.SHOW_TEXT);
        for (let text = words.nextNode(); text; text = words.nextNode()) {
            glyph.selectNodeContents(text);
            if (!visible(glyph.getBoundingClientRect(), before)) continue;
            for (let i = 0; i < text.length; i++) {
                if (!text.data[i].trim()) continue;
                glyph.setStart(text, i); glyph.setEnd(text, i + 1);
                const box = glyph.getBoundingClientRect();
                if (!visible(box, before)) continue;
                const original = text.data;
                return () => {
                    if (!root.contains(row) || row.dataset.historyId !== id || !row.contains(text) || text.data !== original)
                        return NaN;
                    const now = glyph.getBoundingClientRect();
                    return visible(now, band(root)) ? now.top - box.top : NaN;
                };
            }
        }
    }
    throw new Error('No visible text at the reading position');
}""".replace('READ_BAND', READ_BAND)

# A standalone reply can earn credit as soon as its row intersects the band, before a full line fits. Full text
# fragments remain a separate witness of readability; dispatch geometry is not a compositor timestamp.
TEXT_VIEW = """(feed, row, band) => {
    if (!feed || !row) return {shown: false, lines: 0, readable: 0, startsInBand: false};
    band ??= window.__feedBand(feed);
    const box = row.getBoundingClientRect();
    const shown = band.bottom > band.top && row.isConnected && !!row.getClientRects().length
        && box.bottom > band.top && box.top < band.bottom;
    const message = row.querySelector('.message') || row;
    const walker = document.createTreeWalker(message, NodeFilter.SHOW_TEXT);
    const range = document.createRange(), rows = [];
    for (let text = walker.nextNode(); text; text = walker.nextNode()) {
        if (!text.data.trim()) continue;
        range.selectNodeContents(text);
        rows.push(...[...range.getClientRects()].filter(r => r.width > 0 && r.height > 0));
    }
    const inBand = r => !!r && r.top >= band.top - 1 && r.bottom <= band.bottom + 1
        && r.left >= band.left - 1 && r.right <= band.right + 1;
    return {shown, lines: rows.length, readable: rows.filter(inBand).length, startsInBand: inBand(rows[0]), band,
        textTop: rows[0]?.top ?? null, textBottom: rows.at(-1)?.bottom ?? null};
}"""

# The page's socket is this stand-in: it opens, beats like the server's socket, and delivers the frames the player
# pushes (``__feedPush``). History reads in flight are counted for the rest check (``__feedReads``).
INIT = """((targets) => {
    window.__feedBand = (READ_BAND);
    window.__feedTextView = (TEXT_VIEW);
    window.__feedExpect = ([project, revision, ts]) => {
        (targets[project] ??= {})[revision] = ts;
    };
    const sockets = [];
    class FeedSocket extends EventTarget {
        constructor(url) {
            super();
            this.url = String(url); this.readyState = 0; this.onopen = this.onmessage = this.onclose = this.onerror = null;
            sockets.push(this);
            setTimeout(() => { this.readyState = 1; this._fire(new Event('open')); this._beat(); }, 20);
            this._timer = setInterval(() => this._beat(), 10000);
        }
        _fire(event) {
            this['on' + event.type]?.call(this, event);
            this.dispatchEvent(event);
        }
        _beat() { if (this.readyState === 1) this._deliver({type: 'heartbeat'}); }
        _deliver(frame) { this._fire(new MessageEvent('message', {data: JSON.stringify(frame)})); }
        send() {}
        close() { this.readyState = 3; clearInterval(this._timer); this._fire(new Event('close')); }
    }
    Object.assign(FeedSocket, {CONNECTING: 0, OPEN: 1, CLOSING: 2, CLOSED: 3});
    window.WebSocket = FeedSocket;
    window.__feedPush = frame => { for (const socket of sockets) if (socket.readyState === 1) socket._deliver(frame); };
    window.__feedOpen = () => sockets.some(socket => socket.readyState === 1);
    window.__feedReads = {inflight: 0, done: 0};
    const nativeFetch = window.fetch.bind(window);
    window.fetch = (input, init) => {
        const url = new URL(typeof input === 'string' ? input : input?.url || '', location.href);
        if (url.pathname === '/api/ui/preferences' && init?.method === 'POST') {
            const revisions = JSON.parse(init.body || '{}').project_seen_revision;
            if (revisions) {
                const views = {};
                const current = document.querySelector('.nav-project-row[aria-current="page"]')?.dataset.projectId;
                const drawer = document.body?.classList.contains('nav-drawer-open') ?? false;
                for (const [project, revision] of Object.entries(revisions)) {
                    const ts = targets[project]?.[revision];
                    // The room's product DOM, not the next scripted destination or its inert status.
                    const room = document.getElementById(`panel-pchat-${project}`);
                    const active = current === project && !!room?.closest('#project-panel.open:not([hidden])')
                        && !room.hidden && !room.hasAttribute('data-leaving') && !document.hidden;
                    const feed = room?.querySelector('.chat-messages');
                    const node = ts ? feed?.querySelector(`.chat-bubble.assistant[data-ts="${Date.parse(ts)}"]`) : null;
                    views[project] = {revision, ts: ts ?? null, current: current ?? null, drawer, active,
                        historyId: node?.dataset.historyId ?? null,
                        ...window.__feedTextView(feed, node)};
                }
                // Keep this observation on its own request even if delivery crosses a navigation or snapshot.
                const headers = new Headers(init.headers);
                headers.set('RECEIPT_VIEW_HEADER', JSON.stringify(views));
                return nativeFetch(input, {...init, headers});
            }
        }
        if (url.pathname !== '/api/chat/history') return nativeFetch(input, init);
        window.__feedReads.inflight += 1;
        const settle = () => { window.__feedReads.inflight -= 1; window.__feedReads.done += 1; };
        return nativeFetch(input, init).then(response => {
            const json = response.json.bind(response);
            response.json = () => json().finally(settle);
            return response;
        }, error => { settle(); throw error; });
    };
})""".replace('READ_BAND', READ_BAND).replace('TEXT_VIEW', TEXT_VIEW).replace('RECEIPT_VIEW_HEADER', RECEIPT_VIEW_HEADER)

# The room's feed as the reader sees it, in the page's coordinates: the read band between the bar's reach and the
# composer (project_read_state.js readBand), the row at its top, the row read before (``place``, by its identity), the
# words read where the band's top crosses a line of text in that row (``word``) and where the words read before lie now
# (``wordThen``, by a token the page keeps), a
# message named by its words (``named``: an unread room's newest arrival, a quote's target), a photo's picture named
# by its caption (``picture``: whether it still loads, its row and the row after it), whether the newest reply's row
# intersects the band and which lines are readable, the live edge, the newest row, ↓ and duplicated rows. A row is a keyed bubble, or the
# keyed item inside an unkeyed one (a photo's).
FACTS = """([sel, place, words, reply, photo, read]) => {
    const feed = document.querySelector(sel);
    if (!feed || !feed.getClientRects().length) return null;
    const page = feed.parentElement, band = window.__feedBand(feed);
    const {top, bottom} = band;
    const keyed = '[data-history-id], [data-client-message-id]';
    const rows = [...feed.querySelectorAll(keyed)]
        .filter(node => { const bubble = node.closest('.chat-bubble'); return !bubble || bubble === node || !bubble.matches(keyed); })
        .filter(node => node.getClientRects().length);
    const id = node => node.dataset.historyId || 'client:' + node.dataset.clientMessageId;
    const at = node => {
        const box = node.getBoundingClientRect();
        return {id: id(node), y: box.top, top: box.top - top, bottom: box.bottom - top, height: box.height};
    };
    const first = rows.find(node => node.getBoundingClientRect().bottom > top + 1);
    const held = place && rows.find(node => id(node) === place);
    // The words read: in a block of text begun above the band's top and reaching past it, the character the engine's
    // caret finds just below that top at the block's left 16 px in (where the reading owner looks,
    // chat_reading_position.js wordAt).
    const tokens = window.__feedWords ??= [];
    const caret = (x, y) => {
        const hit = document.caretPositionFromPoint?.(x, y) || document.caretRangeFromPoint?.(x, y);
        const node = hit?.offsetNode || hit?.startContainer, at = hit?.offset ?? hit?.startOffset;
        return node?.nodeType === 3 && node.length ? {node, at: Math.min(at, node.length - 1)} : null;
    };
    const glyph = ({node, at}) => {
        const range = document.createRange();
        range.setStart(node, at); range.setEnd(node, at + 1);
        return range.getBoundingClientRect();
    };
    let word = null;
    const start = first && caret((first.querySelector('.message') || first).getBoundingClientRect().left + 2, top + 1);
    let block = start && first.contains(start.node) ? start.node.parentElement : null;
    while (block && getComputedStyle(block).display === 'inline') block = block.parentElement;
    const line = block?.getBoundingClientRect();
    if (line && line.top < top && line.bottom > top + 1) {
        const found = caret(line.left + Math.min(16, line.width / 2), top + 1);
        if (found && block.contains(found.node)) {
            word = {id: tokens.push(found) - 1, y: glyph(found).top, text: found.node.data.slice(found.at, found.at + 24)};
        }
    }
    const then = Number.isInteger(read) ? tokens[read] : null;
    const wordThen = then?.node.isConnected ? {y: glyph(then).top} : null;
    // A message by its words: its keyed bubble, or the keyed item in an unkeyed one (a photo's), the row a landing aims at.
    const bubble = text => {
        const node = text && [...feed.querySelectorAll('.chat-bubble')].find(item => item.querySelector('.message')?.textContent.includes(text));
        return node && !node.matches(keyed) ? [...node.querySelectorAll(keyed)].find(item => item.textContent.includes(text)) || node : node;
    };
    const named = bubble(words), newestReply = bubble(reply);
    const item = photo ? [...feed.querySelectorAll('.chat-gallery-item')].find(node => node.textContent.includes(photo)) : null;
    const image = item?.querySelector('img'), img = image?.getBoundingClientRect();
    // The picture's own row and the row after it: the passage that follows a picture growing up out of view.
    const own = item && rows.find(node => node === item || node.contains(item));
    const after = own && rows[rows.indexOf(own) + 1];
    const replyView = window.__feedTextView(feed, newestReply, band);
    const newest = rows.at(-1), button = page.querySelector('.chat-scroll-bottom-btn');
    const count = (keys, map = new Map()) => { for (const key of keys) map.set(key, (map.get(key) || 0) + 1); return map; };
    // A reply drawn twice shows its words twice (a photo's menu repeats by design: media bubbles are not compared).
    const texts = [...feed.querySelectorAll('.chat-bubble:not(:has(.chat-photo-open)) > .message')]
        .map(node => node.textContent.trim().slice(0, 60)).filter(Boolean);
    const twice = [...count(rows.map(id)), ...count(texts)].filter(([, n]) => n > 1).map(([key]) => key);
    return {scrollTop: feed.scrollTop, scrollHeight: feed.scrollHeight, clientHeight: feed.clientHeight,
        gap: feed.scrollHeight - feed.scrollTop - feed.clientHeight, band,
        first: first ? at(first) : null, place: held ? at(held) : null, word, wordThen, named: named ? at(named) : null,
        picture: img ? {top: img.top - top, bottom: img.bottom - top, height: img.height, loading: !image.complete,
            row: own ? id(own) : null, next: after ? at(after) : null} : null,
        replyShown: replyView.shown, replyView,
        newest: newest ? {...at(newest), shown: newest.getBoundingClientRect().bottom <= bottom + 1} : null,
        rows: rows.length, resizing: feed.hasAttribute('data-resizing'), twice,
        latest: {shown: Boolean(button?.classList.contains('visible')), busy: button?.getAttribute('aria-busy') === 'true'},
        reads: window.__feedReads?.done || 0, inflight: window.__feedReads?.inflight || 0};
}"""

# A feed at rest: its scroll box and size unchanged for eight frames, no take-back still drawn (the reading owner writes
# it into the scroll once the feed's motion ends), no history read in flight (unless one is held on purpose) and no
# width still moving. Real frames: the engine's own animation clock.
REST = """([sel, held]) => new Promise((done, fail) => {
    let last = '', still = 0;
    const deadline = performance.now() + 20000;
    const tick = () => {
        const feed = document.querySelector(sel);
        const reads = window.__feedReads?.inflight || 0, drawn = feed?.style.getPropertyValue('--feed-owed');
        const now = !feed ? 'none' : [feed.scrollTop, feed.scrollHeight, feed.clientHeight,
            feed.hasAttribute('data-resizing'), held ? 0 : reads, drawn].join('|');
        still = now === last ? still + 1 : 0;
        last = now;
        if (feed && still >= 8 && !feed.hasAttribute('data-resizing') && !drawn && (held || !reads)) return done(still);
        if (performance.now() > deadline) return fail(new Error(`the feed ${sel} never rested: ${now}`));
        requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
})"""


class Reader:
    """The rules of docs/DESIGN.md a feed event touches, checked on the facts before and after it.

    It holds what the reader is doing in each room (following the live edge, or reading a passage) and which rooms
    the page session has opened, so a return is held to "as left" and a first opening to "at its newest message".
    """

    def __init__(self, session: dict):
        self.session = session
        self.mode: dict[str, str] = {}  # room -> 'following' | 'reading'
        self.place: dict[str, dict] = {}  # room -> the row at the band's top when last at rest
        self.room = ''
        self.problems: list[str] = []
        self.buried_revisions: set[tuple[str, int]] = set()

    def note(self, rule: str, ok: bool, facts: dict, detail: str = ''):
        if not ok:
            self.problems.append(f'{rule}: {detail} | facts {json.dumps(_brief(facts))}')

    def following(self, after: dict) -> bool:
        return after['gap'] <= TOLERANCE and bool(after['newest'] and after['newest']['shown'])

    def kept(self, room: str, after: dict) -> tuple[bool, str]:
        """The passage read is where it was, within subpixel rounding: the words read where the read band's top crossed
        a line of text (a width wraps anew what lies above them in their row, never them: DESIGN "Resizing"), else the
        row that was at the band's top, by its identity."""
        place, now = self.place.get(room), after.get('place')
        if not place:
            return False, 'no row read was recorded before this event (a stand error)'
        if not now:
            return False, f'the row read ({place["id"]}) is gone from the feed'
        # On the screen: when a phone keyboard rises or falls the room's height and its composer's air change, the text
        # read must not move.
        word, then = place.get('word'), after.get('wordThen')
        if word and then:
            moved = then['y'] - word['y']
            return abs(moved) <= TOLERANCE, f'the words read in {place["id"]} ({word["text"]!r}) moved {moved:+.1f}px on the screen'
        moved = now['y'] - place['y']
        return abs(moved) <= TOLERANCE, f'the row read ({place["id"]}) moved {moved:+.1f}px on the screen'

    def picture(self, room: str, before: dict, after: dict):
        """A late picture grows away from the place read (DESIGN "History edges"): up out of view when it starts above
        the band's top, so its bottom and the passage after it stay (the row read, or the row after the picture's own
        when that row reaches into the band); down when the reader is on it, so its top and the row read stay."""
        was, now = before.get('picture'), after.get('picture')
        if not (was and now):
            self.note('image: the picture loading is in the feed', False, after, f'picture before {was}, after {now}')
            return
        above, place = was['top'] < 0, self.place.get(room)
        if above and place and place['id'] == was['row']:
            follows, then = was['next'], now['next']
            ok = not follows or bool(then and then['id'] == follows['id']
                                     and abs(then['y'] - follows['y']) <= TOLERANCE)
            detail = f'the row after the picture, {follows and follows["id"]}, is now {then}'
        else:
            ok, detail = self.kept(room, after)
        self.note('image: the passage being read stays where it was', ok, after, detail)
        moved = now['bottom'] - was['bottom'] if above else now['top'] - was['top']
        self.note('image: a picture above the passage grows up out of view' if above else 'image: a picture read grows down',
                  abs(moved) <= TOLERANCE, after, f'its {"bottom" if above else "top"} moved {moved:+.1f}px')

    def grows_up(self, room: str, before: dict | None, after: dict):
        """The case an ``image`` event's ``grows_up`` names holds before its bytes are let go, or a layout change would
        leave the event testing another case (``picture`` holds a followed room only to its end, a picture below the
        band's top to growing down, and passes when no row follows the picture). On the stand's own read band: the
        reader reads, not follows, the picture's own row; the picture, still loading (held for every ``image``), starts
        above the band's top and ends below it, each by more than rounding; the row after it starts inside the band.
        The bytes then grow the picture, and ``picture`` holds its bottom and that row where they were."""
        was, now = (before or {}).get('picture') or {}, after.get('picture') or {}
        place, band = self.place.get(room) or {}, (before or {}).get('band') or {}
        follows = was.get('next')
        for what, ok in (('the reader reads, not follows', self.mode.get(room) == 'reading'),
                         ("the picture starts across the band's top",
                          bool(was) and was['top'] < -TOLERANCE and was['bottom'] > TOLERANCE),
                         ('the row read is its own', bool(was) and place.get('id') == was['row']),
                         ('the row after it starts inside the band',
                          bool(follows) and 0 < follows['top'] < band.get('height', 0))):
            self.note(f'image: before its bytes, {what} (else the event tests another case)', ok, before or after,
                      f'{self.mode.get(room)}, row read {place.get("id")}, band {band.get("height")}px, picture {was}')
        self.note('image: its bytes grow the picture', bool(was and now) and now['height'] > was['height'] + TOLERANCE,
                  after, f'picture {was} -> {now}')

    def key_growth(self, event: dict, after: dict, pair: dict):
        """A row above the line read grows while the key still animates its page: the line travels by the key's own way.
        The same key runs twice alone from the same place, the matched controls, then with the growth, which must land
        between that run's first and last step of the engine's own (a scroll the app's own write makes is none), or the
        run tested nothing and the check fails. No frame draws the line back, and at rest the line stands where the key
        alone took it, within what the two runs alone differ by: a write that stops the page (WebKit) or a growth left
        in view leaves it short by more."""
        alone, again, grown = pair.get('alone'), pair.get('again'), pair.get('grown')
        if not (alone and again and grown):
            self.note('key: the same key ran alone twice and with a growth (a stand error)', False, after, json.dumps(pair))
            return
        way = -1 if event['key'] in ('PageUp', 'ArrowUp', 'Home') else 1
        travel = {name: way * (run['start']['y'] - run['end']['y']) for name, run in pair.items()}
        own = min(grown['writes'], default=None)
        steps = [time for time in grown['scrolls'] if own is None or time < own]
        self.note('key: the row grows that much between the first and the last step of the key\'s own in that run '
                  '(else the run tested nothing)',
                  grown['grown'] >= event['grow'] - TOLERANCE and grown['grownAt'] is not None
                  and bool(steps) and steps[0] <= grown['grownAt'] < steps[-1], after,
                  f'grew {grown["grown"]:.0f}px at {grown["grownAt"]}ms; the key\'s steps {steps[:1]}..{steps[-1:]}ms, '
                  f'the app\'s first write at {own}ms')
        self.note('key: alone, the key moves the feed by the engine\'s animation, the app writing nothing',
                  not alone['writes'] and not again['writes'], after, f'writes {alone["writes"]}, {again["writes"]}')
        starts = [run['start']['y'] for run in (alone, again, grown)]
        self.note('key: the reader is back where the key started (else a stand error)',
                  max(starts) - min(starts) <= TOLERANCE, after, f'the line at {starts} px')
        # A page is as tall as the feed above the composer: every run starts from one height of each, and the key alone
        # really pages (at least half the feed), or the runs compare different keys.
        heights = [(run['start'].get('feed'), run['start'].get('composer')) for run in (alone, again, grown)]
        self.note('key: every run starts with the same feed and composer heights (else a stand error)',
                  heights.count(heights[0]) == 3 and None not in heights[0], after, f'feed and composer {heights}')
        self.note('key: the key alone pages the line at least half the feed (else a stand error)',
                  min(travel['alone'], travel['again']) >= (alone['start'].get('feed') or 0) / 2 > 0, after,
                  f'alone {travel["alone"]:.0f}px and {travel["again"]:.0f}px in a feed of {alone["start"].get("feed")}px')
        for name, run in pair.items():
            back = max((way * (later - before) for before, later in zip(run['ys'], run['ys'][1:])), default=0)
            self.note(f'key: no frame draws the line read back ({name})', back <= TOLERANCE and len(run['ys']) > 2,
                      after, f'{back:+.1f}px back over {len(run["ys"])} frames')
        low, high = sorted((travel['alone'], travel['again']))
        self.note('key: a row growing above takes nothing from the key\'s way and adds nothing',
                  low - TOLERANCE <= travel['grown'] <= high + TOLERANCE, after,
                  f'alone {low:.0f} to {high:.0f}px, with {grown["grown"]:.0f}px grown {travel["grown"]:.0f}px')

    def receipts(self, receipts: list[dict], facts: dict | None):
        """A POST earned in the shown room may arrive late. Its reply must intersect the band at dispatch."""
        for receipt in receipts:
            view = receipt.get('view') or {}
            self.note('a read receipt needs its own visible reply', bool(view.get('active') and view.get('historyId')
                      and view.get('shown') and view.get('revision') == receipt['seen']), facts or {},
                      json.dumps(receipt))
            self.note('a buried revision earns no receipt, even when delivery is late',
                      (receipt['room'], receipt['seen']) not in self.buried_revisions, facts or {}, json.dumps(receipt))

    def landed(self, after: dict) -> bool:
        """The named message shows its start in the read band, clear of the bar and of the composer."""
        named = after.get('named')
        return bool(named) and -TOLERANCE <= named['top'] <= after['band']['height'] - min(24, named['height'])

    def settle(self, room: str, after: dict, edge: float = TOLERANCE, kind: str = ''):
        """What the reader is doing once an event has settled: following when the feed rests at its live edge (a
        gesture toward the end that stops within the app's live edge, 48 px, follows: wheel, swipe or key). The words
        read stay those the reader last moved to while the app keeps them (a wrap moves the line they begin)."""
        self.mode[room] = 'following' if after['gap'] <= edge else 'reading'
        was, then, word = self.place.get(room) or {}, after.get('wordThen'), after.get('word')
        if kind not in READER_MOVES and was.get('word') and then and abs(then['y'] - was['word']['y']) <= TOLERANCE:
            word = was['word']
        self.place[room] = {**after['first'], 'word': word} if after.get('first') else None

    def check(self, event: dict, before: dict | None, after: dict | None, extra: dict | None = None):
        kind = next(iter(event))
        room = self.room
        if after is None:
            self.problems.append(f'{kind}: the room {room!r} shows no feed')
            return
        self.note('a row shows once', not after['twice'], after, f'rows shown twice: {after["twice"]}')
        if event.get('buried_unread'):
            # No entire line is weaker than no overlap. Watch the server revision as well, since the next
            # arrival can make the room unread again even if this one was already credited.
            revision = (extra or {}).get('buried_revision')
            named = bool(room and room != 'main' and type(revision) is int and revision > 0)
            self.note('a buried revision is observed in a Project', named, after, f'{room}: {revision}')
            if named:
                self.buried_revisions.add((room, revision))
            self.note('the buried reply does not overlap the read band', not after['replyShown'], after)
            self.note('the buried revision stays unread at the jump', (extra or {}).get('read') is False,
                      after, f'{room}: {revision}')
        self.receipts((extra or {}).get('receipts', []), after)
        if 'image' in event:  # its bytes come with the event: a picture loaded before (a hold run out) compares nothing
            was = (before or {}).get('picture')
            self.note(f'{kind}: the picture still loads until its event (else a stand error)',
                      bool(was and was['loading']), before or after, f'picture {was}')
        if event.get('grows_up'):
            self.grows_up(room, before, after)
        away = (extra or {}).get('away')
        if away:  # a reply in a Project room not shown
            self.note('a room not shown with a new reply is marked unread in the list', away['marked'], after, away['room'])
        if 'marked' in (extra or {}):
            self.note('a room read loses its unread mark in the list, one still unread keeps it', extra['marked'], after,
                      f'read receipt {extra["read"]}')
        if 'read' in (extra or {}):
            credited, visible = extra['read'], after['replyShown']
            detail = f'read receipt {credited}, newest reply shown {visible}'
            if room == 'main':  # the stand does not capture a dispatch view for Main
                self.note('Main is read once its newest reply is shown, and only then', credited == visible,
                          after, detail)
            else:
                self.note('a newest reply still visible at settle earns credit', not visible or credited,
                          after, detail)
                # Player checks only a new advance here. Reader.receipts checks each witness;
                # an older scroll position at settle does not undo a valid dispatch view.
                if credited:
                    self.note('a new Project credit has its own receipt',
                              any(r['room'] == room for r in extra.get('receipts', [])), after, detail)
        if 'reply_in_view' in event:
            readable = after['replyView']['readable'] > 0
            self.note('the fixture puts the newest reply where intended', event['reply_in_view'] == readable,
                      after, f'reply lines {after["replyView"]}')
        if 'reads_words' in event:
            self.note("the fixture puts the read band's top where intended", event['reads_words'] == bool(after.get('word')),
                      after, f'the words read {after.get("word")}')
        toward_end = (kind in ('wheel', 'swipe') and event[kind] > 0
                      or kind == 'key' and event['key'] in ('PageDown', 'End'))
        edge = LIVE_EDGE if toward_end else TOLERANCE
        if 'expect' in event:
            self.note(f'{kind}: the reader is then {event["expect"]}',
                      ('following' if after['gap'] <= edge else 'reading') == event['expect'], after)
        if kind == 'open':
            target = event['open']
            if target in self.mode:  # a return within the page session finds the room as left
                if self.mode[target] == 'following':
                    self.note('a return to a followed room follows the fresh end', self.following(after), after)
                else:
                    ok, detail = self.kept(target, after)
                    self.note('a return to older history keeps that place', ok, after, detail)
                    self.note('a return to older history keeps ↓ shown', after['latest']['shown'], after)
            elif self.session['rooms'][target].get('unread'):
                self.note('an unread room opens on its newest arrival', after['replyView']['startsInBand'], after,
                          f'its newest arrival at {after.get("replyView")}')
            else:
                self.note('a room first opens at its newest message', self.following(after), after)
        elif kind in ('arrive', 'image', 'viewport', 'drag', 'keyboard', 'older', 'release', 'pause'):
            # Whatever changes around the room shown (a reply here or elsewhere, a page, a photo, a size), its
            # reader keeps doing what they did: the live edge follows, a passage being read stays.
            if self.mode.get(room) == 'following' and kind != 'older':
                self.note(f'{kind}: the live edge follows', self.following(after), after)
            elif kind == 'image':
                self.picture(room, before, after)
            else:
                ok, detail = self.kept(room, after)
                self.note(f'{kind}: the passage being read stays where it was', ok, after, detail)
                if kind == 'arrive' and event['arrive'] == room:
                    self.note('arrive: a new reply stays below the passage', after['gap'] > TOLERANCE, after)
                    self.note('arrive: ↓ stays shown while reading', after['latest']['shown'], after)
                if kind == 'older':
                    self.note('older: an older page lands above the passage', after['rows'] > before['rows'], after,
                              f'{before["rows"]} rows before, {after["rows"]} after')
        elif kind in ('wheel', 'swipe', 'key'):
            delta = event.get('wheel', event.get('swipe'))
            if kind == 'key':
                delta = -1 if event['key'] in ('PageUp', 'ArrowUp', 'Home') else 1
            at_edge = before['scrollTop'] <= 0 if delta < 0 else before['gap'] <= TOLERANCE
            moved = after['scrollTop'] - before['scrollTop']
            self.note(f'{kind}: the gesture scrolls the feed', at_edge or (moved < 0 if delta < 0 else moved > 0), after,
                      f'scrollTop {before["scrollTop"]} -> {after["scrollTop"]} for {delta}')
            # The text moves by the gesture's own way, never by a jump the page adds (a page landing above moves
            # scrollTop, not the text): the row read before it travels its way, at most as far as the wheel or the
            # finger went (a swipe ends at rest, no fling) or a page key's screen, give or take a line.
            place, now = self.place.get(room), after.get('place')
            if place and now and event.get('key') not in ('End', 'Home'):
                travelled = place['y'] - now['y']
                reach = (before['clientHeight'] if kind == 'key' else abs(delta)) + 24
                self.note(f'{kind}: the text travels by the gesture, never a jump',
                          travelled * delta >= -TOLERANCE and abs(travelled) <= reach, after,
                          f'the row read travelled {travelled:+.0f}px for a gesture of {delta}')
                if kind == 'wheel' and 'image' in event:
                    # A photo above the passage that arrives while the wheel moves it adds nothing to the gesture and
                    # takes nothing from it: the row read travels exactly the wheel's way. The fixture keeps the
                    # picture above the band and the passage off both edges, where the wheel itself would stop short.
                    was, pic, step = before.get('picture'), after.get('picture'), (extra or {}).get('loaded_at_step')
                    self.note('wheel: the picture arrives while the wheel still moves (else a stand error)',
                              step is not None, after, f'{extra}')
                    self.note('wheel: the picture grows above the band, the passage off the edges (a fixture error)',
                              bool(was and pic and max(was['bottom'], pic['bottom']) < -TOLERANCE
                                   and pic['height'] > was['height'] + TOLERANCE)
                              and not at_edge and after['scrollTop'] > 0 and after['gap'] > TOLERANCE,
                              after, f'picture {was} -> {pic}')
                    self.note('wheel: a picture arriving above moves the text by the wheel, exactly',
                              abs(travelled - delta) <= TOLERANCE, after,
                              f'the row read travelled {travelled:+.1f}px for a wheel of {delta}')
                    # Held while the wheel turns, the take-back is written once the feed rests (twelve still frames).
                    writes = (extra or {}).get('writes') or []
                    self.note('wheel: the app writes the feed\'s scroll only once the wheel rests, by one write, to a place',
                              len(writes) == 1 and writes[0][0] != 'scrollBy' and writes[0][1] >= WHEEL_REST_FRAMES, after,
                              f'each write and the frames the feed had stood still before it: {writes}')
            elif kind == 'wheel' and 'image' in event:
                self.note('wheel: a picture arriving above moves the text by the wheel, exactly', False, after,
                          f'no row read to follow ({place and place["id"]} is now {now})')
            if kind == 'key' and 'grow' in event:
                self.key_growth(event, after, (extra or {}).get('key_pair') or {})
        elif kind == 'quote':
            self.note('quote: a quote lands on the row it quotes', self.landed(after), after,
                      f'the quoted row at {after.get("named")}')
        elif kind == 'latest':
            self.note('latest: ↓ reaches the retained end at once', bool(extra and extra.get('frames') is not None
                                                                         and extra['frames'] <= 3), after, f'{extra}')
            if not (extra or {}).get('held'):
                self.note('latest: ↓ then follows the present', self.following(after), after)
        if kind != 'hold':
            self.settle(room, after, edge, kind)
        if kind == 'latest' and (extra or {}).get('held'):
            self.mode[room] = 'following'


def _brief(facts: dict | None) -> dict:
    if not facts:
        return {}
    return {key: facts.get(key) for key in ('scrollTop', 'scrollHeight', 'clientHeight', 'gap', 'first', 'place', 'word',
                                            'wordThen', 'named',
                                            'picture', 'newest', 'rows', 'resizing', 'latest', 'reads', 'inflight')}
