"""Production SPA, with a scripted wire: a late save makes the mounted row replyable.

The socket and HTTP responses stand in for the host; no second copy of the row is sent as a live chat frame.
"""
from __future__ import annotations

import json
from hashlib import sha256
from urllib.parse import parse_qs, urlsplit

import pytest

from tests._phone_touch import touch
from tests._shared import producer_evidence_dir
from tests._subscription_browser_shared import PREVIEW_SCOPE, PROFILE_FRAME, subscription_ui as subscription_ui
from tests.ui_chat_viewport_smoke import _CAPTURE_TEST_SOCKET, _SETTLE_TWO_FRAMES

pytestmark = pytest.mark.ui_browser
FEED = '#chat-messages'
MENU = 'body > .chat-row-menu[role="menu"]:not([data-leaving])'
REPLY = f'{MENU} [data-row-action="reply"]'
COPY = f'{MENU} [data-row-action="copy"]'
QUOTE = '.chat-reply-selection-action'
WORDS = 'The prism casts a copper stripe.'
DRAFT = 'Please compare the two angles.'


@pytest.fixture
def shell_ui(request, monkeypatch):
    monkeypatch.setenv('OUROBOROS_UI_BROWSER_ENGINE', request.param)
    return request.getfixturevalue('subscription_ui')


def row(n, words=WORDS, *, ts=None, role='assistant', stream='chat', kind='chat', **fields):
    ts = ts or f'2024-04-02T12:00:{n:02d}Z'
    words_digest = sha256(f'{stream}:{n}:{words}'.encode()).hexdigest()
    key = f'pending:{stream}:1@{ts}#{words_digest}'
    # Committed metadata participates in the row address; the original retry key is opaque to the client.
    revisions = {'1': n}
    stored_digest = sha256(f'{words_digest}:room_revisions={revisions}'.encode()).hexdigest()
    assert not words_digest.startswith(stored_digest[:12])
    address = f'row:1@{ts}#{stored_digest[:12]}'
    identity = f'{stream}:{n}'
    live = dict(type=kind, role=role, chat_id=1, content=words, ts=ts, pending_row=key, **fields)
    saved = dict(role=role, chat_id=1, ts=ts, text=words, history_id=identity, row_address=address,
                 room_revisions=revisions, **fields)
    if kind != 'chat':
        saved['msg_type'] = kind
    receipt = dict(type='chat_row_saved', pending_row=key, chat_id=1, ts=ts, row_address=address,
                   stored_history_id=identity, task_id=fields.get('task_id', ''), room_revisions=revisions)
    return live, saved, receipt


def proactive(n, words=WORDS, **fields):
    return row(n, words, task_id='prism-study', system_type='proactive_message', **fields)


class Wire:
    def __init__(self, ui):
        self.ui = ui
        self.history = []
        self.receipts = {}
        self.sent = []
        self.views = []
        self.main_seen = 0
        self.wait_for_reader = False
        self.reader_acknowledged = False
        self.held_gets = []

    def open(self, page):
        sockets, polls = [], []
        self.views.append((page, sockets, polls))
        origin = urlsplit(self.ui['url']).netloc
        page.route('**/*', lambda route: route.fallback() if urlsplit(route.request.url).netloc == origin else route.abort())
        page.route('**/api/chat/history*', lambda route: route.fulfill(json=self.history_page()))

        def read_receipts(route):
            query = parse_qs(urlsplit(route.request.url).query)
            assert query.get('chat_id') == ['1'], query
            keys = query.get('pending', [])
            assert 0 < len(keys) <= 32, query
            available = [self.receipts[key] for key in keys if key in self.receipts]
            reply = lambda: self.answer_lookup(route, polls, keys, available)  # noqa: E731
            # Keep the client's first successful response behind the other window's saved read cursor. Each
            # response keeps the result as of its own request; the first empty response is never rewritten.
            if available and self.wait_for_reader and not self.reader_acknowledged:
                self.held_gets.append(reply)
            else:
                reply()

        def connected(socket):
            sockets.append(socket)
            socket.on_message(lambda message: self.receive(socket, json.loads(message)))
            socket.send(PROFILE_FRAME)
            socket.send(json.dumps({'type': 'heartbeat'}))

        page.route('**/api/chat/receipts*', read_receipts)
        page.route_web_socket('**/ws', connected)
        page.add_init_script(f'({_CAPTURE_TEST_SOCKET})()')
        page.goto(self.ui['url'] + '/', wait_until='domcontentloaded')
        page.wait_for_selector(f'{FEED}[data-history-hydrated=true]', state='attached')
        page.wait_for_function('() => window.__testSockets.at(-1)?.readyState === WebSocket.OPEN')
        return page

    def history_page(self):
        rows = sorted(self.history, key=lambda row: row['ts'])
        progress_count = sum(bool(item.get('is_progress')) for item in rows)
        count = len(rows) - progress_count
        span = lambda n: {'from': 0, 'to': n, 'chain': 'prism', 'gaps': []}  # noqa: E731
        last = next((item for item in reversed(rows) if not item.get('is_progress')), None)
        latest = {'latest_message': {'history_id': last['history_id'], 'out_of_order': False}} if last else {}
        return {'profile_scope': PREVIEW_SCOPE, 'messages': rows, 'progress': [], 'has_more': False,
                'page_cursor': 'prism-history', 'window': {'complete': True, **latest}, 'coverage': {
                    'v': 1, 'view': 'prism', 'upper': {'chat': count, 'progress': progress_count},
                    'spans': {'chat': span(count), 'progress': span(progress_count)}}}

    @staticmethod
    def answer_lookup(route, polls, keys, available):
        polls.append((keys, available))
        route.fulfill(json={'receipts': available, 'profile_scope': PREVIEW_SCOPE})

    def prepare_reader(self, page, revision):
        page.route('**/api/ui/preferences', self.read_cursor)
        page.route('**/api/state*', lambda route: route.fulfill(json={
            'sha': '', 'supervisor_ready': True, 'projects': [], 'active_chat_activities': [],
            'main_visible_revision': revision,
        }))

    def read_cursor(self, route):
        if route.request.method == 'POST':
            revision = (route.request.post_data_json or {}).get('main_seen_revision', 0)
            self.main_seen = max(self.main_seen, revision)
        route.fulfill(json={'main_seen_revision': self.main_seen, 'project_seen_revision': {}, 'read_ahead_revisions': {}})

    def let_reader_reopen(self, page, receipt, *, navigate=None):
        revision = receipt['room_revisions']['1']

        def marks_read(response):
            request = response.request
            return (request.method == 'POST' and response.url.endswith('/api/ui/preferences')
                    and (request.post_data_json or {}).get('main_seen_revision') == revision)

        with page.expect_response(marks_read, timeout=12_000) as read:
            if navigate is None:
                page.reload(wait_until='domcontentloaded')
            else:
                navigate(page)
            expect_address(page, receipt)
        assert read.value.ok and read.value.json()['main_seen_revision'] == self.main_seen == revision
        self.reader_acknowledged = True
        for reply in self.held_gets:
            reply()
        self.held_gets.clear()

    def receive(self, socket, frame):
        if frame.get('type') != 'chat':
            return
        self.sent.append(frame)
        source = next(item for item in self.history if item['row_address'] == frame['reply_to'])
        _, saved, _ = row(40 + len(self.sent), frame['content'], role='user', source='web')
        saved.update(client_message_id=frame['client_message_id'], sender_session_id=frame.get('sender_session_id', ''),
                     reply_to={'address': source['row_address'], 'chat_id': 1, 'role': source['role'],
                               'snippet': source.get('caption') or source['text'],
                               **({'excerpt': frame['reply_excerpt']} if frame.get('reply_excerpt') else {})})
        self.history.append(saved)
        socket.send(json.dumps({**saved, 'type': 'chat', 'content': saved['text']}))

    def publish(self, index, frame):
        page, sockets, _ = self.views[index]
        sockets[-1].send(json.dumps(frame))
        # A frame is asynchronous even though the fixture sent it synchronously.
        page.evaluate(_SETTLE_TWO_FRAMES)

    def save(self, source):
        _, saved, receipt = source
        self.history.append(saved)
        self.receipts[receipt['pending_row']] = receipt
        return receipt


def open_named_work(wire, page):
    from playwright.sync_api import expect

    task_id, name = 'optics-inspection', 'Inspect the optics bench'
    wire.publish(0, {'type': 'task_named', 'task_id': task_id, 'suggested_name': name, 'title': name})
    # Ordinary model progress creates the work card before the separate System line arrives.
    frame, _, progress = row(2, 'Checking the alignment of the first lens.', stream='progress',
                             task_id=task_id, is_progress=True, narration=True, cancelable=True)
    del frame['pending_row']
    wire.publish(0, {**frame, 'row_address': progress['row_address']})
    card = page.locator(f'{FEED} .chat-live-card[data-task-id="{task_id}"]')
    expect(card.locator('[data-live-title]')).to_have_text(name)
    if card.get_attribute('data-expanded') != '1':
        card.locator('[data-live-disclosure]').click()
    expect(card).to_have_attribute('data-expanded', '1')
    return task_id, card


def pause_notice(task_id):
    # owner_pause_control._announce_finishing_reviews sends ordinary System progress, not a placed
    # task_pause_notice. Its LOG and CHAT projections differ; only one CHAT row can be quoted.
    words = 'The review that was finishing under the Pause has ended; the task stays paused until Resume.'
    source = row(3, words, stream='progress', role='system', system_type='owner_pause_notice',
                 task_id=task_id, is_progress=True, narration=False,
                 notice={'code': 'pause_review_finished', 'template': words, 'values': {}})
    live = source[0]
    companion = {'type': 'log', 'data': {**{key: value for key, value in live.items() if key != 'pending_row'},
                 'type': 'send_message', 'direction': 'out', 'text': words, 'chat_row_companion': True}}
    return source, companion


def addressed(page, receipt):
    return page.locator(f'{FEED} [data-row-address={json.dumps(receipt["row_address"])}]')


def bubbles(page, words=WORDS):
    return page.locator(f'{FEED} > .chat-bubble', has_text=words)


def open_menu(page, target):
    target.click(button='right', position={'x': 5, 'y': 5})
    page.locator(MENU).wait_for()


def expect_address(page, receipt, *, timeout=4000):
    from playwright.sync_api import expect

    expect(addressed(page, receipt), 'late save must address the mounted row without a second content frame').to_have_count(
        1, timeout=timeout)


def pick_and_send(wire, page, receipt, snippet, *, jump=False):
    page.locator(REPLY).click()
    send_staged(wire, page, receipt, snippet, jump=jump)


def send_staged(wire, page, receipt, snippet, *, jump=False, excerpt=None):
    from playwright.sync_api import expect

    field = page.locator('#chat-input')
    expect(page.locator('.chat-quote--composer .chat-quote-text')).to_contain_text(snippet)
    expect(field).to_have_value(DRAFT)
    previous = len(wire.sent)
    page.locator('#chat-send').click()
    sent = page.locator(f'{FEED} .chat-bubble.user').filter(has=page.get_by_text(DRAFT, exact=True)).last
    expect(sent.locator('.chat-quote-text')).to_contain_text(snippet)
    assert len(wire.sent) == previous + 1
    assert (wire.sent[-1]['reply_to'], wire.sent[-1]['content']) == (receipt['row_address'], DRAFT)
    assert wire.sent[-1].get('reply_excerpt') == excerpt
    if jump:
        # The production UI can suppress a sent quote directly below its source. The marker sent before Reply
        # keeps the quote visible, so its jump must land on the targeted row (and only that row).
        sent.locator('.chat-quote-main').click()
        expect(page.locator(f'{FEED} .is-quote-target')).to_have_attribute('data-row-address', receipt['row_address'])


def select_passage(body, text, start):
    # Set the browser's Selection once, through a real Range on the rendered body. In particular, do not synthesize
    # selectionchange, reselect the words or invoke a production selection helper after delivery.
    body.evaluate("""(body, [text, start]) => {
        const runs = document.createTreeWalker(body, NodeFilter.SHOW_TEXT);
        let node;
        while ((node = runs.nextNode()) && node.data.slice(start, start + text.length) !== text) {}
        if (!node) throw Error('Passage not rendered in a text node: ' + text);
        const selection = getSelection(), range = document.createRange();
        range.setStart(node, start); range.setEnd(node, start + text.length);
        selection.removeAllRanges(); selection.addRange(range);
        window.selectedPassage = { node, focus: document.activeElement };
    }""", [text, start])


def expect_passage(page, text, start):
    assert page.evaluate("""() => {
        const s = getSelection(), witness = window.selectedPassage;
        const field = document.getElementById('chat-input');
        return [s.anchorNode === witness.node && s.focusNode === witness.node, s.toString(),
            s.anchorOffset, s.focusOffset, document.activeElement === witness.focus,
            field.selectionStart, field.selectionEnd];
    }""") == [True, text, start, start + len(text), True, 7, 14]


@pytest.mark.parametrize('shell_ui', ['webkit', 'chromium'], indirect=True)
def test_late_save_updates_the_open_copy_menu_in_place(shell_ui, tmp_path, request):
    from playwright.sync_api import expect

    wire = Wire(shell_ui)
    # Give the pending message enough transcript to reach the lower edge.
    for n in range(1, 15):
        wire.save(row(n, f'Calibration note {n}.'))
    page = wire.open(shell_ui['page'])
    source = proactive(15)
    wire.publish(0, source[0])
    target = bubbles(page)
    expect(target).to_have_count(1)
    separator = row(16, 'The instrument case is closed.')
    separator_receipt = wire.save(separator)
    frame = {key: value for key, value in separator[0].items() if key != 'pending_row'}
    wire.publish(0, {**frame, 'row_address': separator_receipt['row_address'],
                     'history_id': separator_receipt['stored_history_id']})
    field = page.locator('#chat-input')
    field.fill(DRAFT)
    field.evaluate('el => el.setSelectionRange(7, 14)')
    target.evaluate("""node => {
        const feed = node.closest('#chat-messages');
        const bottom = window.visualViewport.height + window.visualViewport.offsetTop;
        feed.scrollTop += node.getBoundingClientRect().top - (bottom - 127);
    }""")
    page.evaluate(_SETTLE_TWO_FRAMES)
    point = target.evaluate("""node => {
        const { right, top } = node.getBoundingClientRect();
        const x = Math.round(right - 10), y = Math.round(top + 12);
        return { x, y, gap: window.visualViewport.height + window.visualViewport.offsetTop - y,
            hits: node.contains(document.elementFromPoint(x, y)) };
    }""")
    assert point['hits'] and 0 < point['gap'] <= 120, point
    page.mouse.click(point['x'], point['y'], button='right')
    copy = page.locator(COPY)
    reply = page.locator(REPLY)
    copy.focus()
    expect(copy).to_be_focused()
    expect(copy).to_be_enabled()
    expect(reply).to_be_visible()
    expect(reply).to_be_disabled()
    expect(reply).to_have_attribute('aria-busy', 'true')
    assert not target.get_attribute('data-row-address')
    target.evaluate("""node => {
        const body = node.querySelector('.message');
        const text = document.createTreeWalker(body, NodeFilter.SHOW_TEXT).nextNode();
        const range = document.createRange(); range.setStart(text, 4); range.setEnd(text, 9);
        getSelection().removeAllRanges(); getSelection().addRange(range);
        const copy = document.activeElement, menu = copy.closest('.chat-row-menu');
        window.replyWitness = {node, text, copy, menu, reply: menu.querySelector('[data-row-action="reply"]')};
    }""")
    select = """() => {
        const s = getSelection(), w = window.replyWitness, field = document.getElementById('chat-input');
        return [s.anchorNode === w.text, s.focusNode === w.text, s.toString(), field.selectionStart, field.selectionEnd];
    }"""
    selected = [True, True, 'prism', 7, 14]
    assert page.evaluate(select) == selected

    evidence = producer_evidence_dir(tmp_path, 'chat-late-reply')
    name = request.node.callspec.params['shell_ui']
    page.screenshot(path=evidence / f'{name}-before.png', animations='disabled', timeout=5000)
    # The screenshot waits for motion to settle but must not change the held range or focus.
    expect(copy).to_be_focused()
    assert page.evaluate(select) == selected
    before = copy.bounding_box()
    # The lower-edge fixture is sensitive to reflow: appending even one Copy-sized command would clamp the menu.
    clearance = copy.evaluate("""node => window.visualViewport.height + window.visualViewport.offsetTop
        - node.closest('.chat-row-menu').getBoundingClientRect().bottom""")
    assert before is not None and 0 <= clearance < before['height'], (point, before, clearance)
    receipt = wire.save(source)
    wire.publish(0, receipt)
    try:
        expect_address(page, receipt)
        expect(reply).to_be_enabled()
    finally:
        page.screenshot(path=evidence / f'{name}-after.png', animations='disabled', timeout=5000)
    expect(copy).to_be_focused()
    expect(copy).to_be_enabled()
    assert addressed(page, receipt).evaluate('node => node === window.replyWitness.node')
    assert copy.evaluate('node => node === window.replyWitness.copy && node.closest(".chat-row-menu") === window.replyWitness.menu')
    assert reply.evaluate('node => node === window.replyWitness.reply && !node.hasAttribute("aria-busy")')
    after = copy.bounding_box()
    assert after == pytest.approx(before, abs=1), (before, after)
    assert copy.evaluate("""node => {
        const { x, y, width, height } = node.getBoundingClientRect();
        return node.contains(document.elementFromPoint(x + width / 2, y + height / 2));
    }""")
    assert page.evaluate(select) == selected
    expect(field).to_have_value(DRAFT)
    pick_and_send(wire, page, receipt, WORDS, jump=True)


@pytest.mark.parametrize('shell_ui', ['webkit', 'chromium'], indirect=True)
def test_late_save_offers_reply_for_an_unchanged_text_selection(shell_ui):
    from playwright.sync_api import expect

    wire = Wire(shell_ui)
    wire.wait_for_reader = True  # in this case only the WS receipt may address the source
    page = wire.open(shell_ui['page'])
    field = page.locator('#chat-input')
    field.fill(DRAFT)
    # Selecting document text while the textarea is still focused can collapse its own selection in Blink.
    # Establish both ranges before saving so the test isolates what the receipt changes.
    field.evaluate('el => { el.blur(); el.setSelectionRange(7, 14); }')
    words = '🌒 The prism casts a copper stripe.'
    source = row(5, words)
    wire.publish(0, source[0])
    target = bubbles(page, words)
    expect(target).to_be_visible()
    assert not target.get_attribute('data-row-address')
    select_passage(target.locator('.message'), 'prism', 7)  # the emoji occupies two UTF-16 units
    page.evaluate(_SETTLE_TWO_FRAMES)
    expect_passage(page, 'prism', 7)
    expect(page.locator(QUOTE)).to_have_count(0)

    receipt = wire.save(source)
    wire.publish(0, receipt)
    expect_address(page, receipt)
    expect(page.locator(QUOTE)).to_be_visible()
    expect_passage(page, 'prism', 7)
    page.get_by_role('button', name='Reply to quote', exact=True).click()
    send_staged(wire, page, receipt, 'prism', excerpt={'text': 'prism', 'start_utf16': 7})


@pytest.mark.parametrize('shell_ui', ['webkit', 'chromium'], indirect=True)
@pytest.mark.parametrize('early_receipt', [False, True], ids=['history-before-receipt', 'receipt-before-live'])
def test_saved_history_keeps_the_selection_beside_highlighted_markdown(shell_ui, early_receipt):
    from playwright.sync_api import expect

    wire = Wire(shell_ui)
    wire.wait_for_reader = True  # recovery GETs cannot race the explicit WebSocket save
    page = wire.open(shell_ui['page'])
    words = '🌒 The prism casts a copper stripe.\n\n```javascript\nconst stripe = true;\n```'
    source = row(5, words)
    source[1]['reply_author_label'] = 'Optics observer'  # only the canonical history carries this fact
    receipt = wire.save(source)
    history_reads = []
    page.route('**/api/chat/history*', lambda route: history_reads.append(route))
    with page.expect_request('**/api/chat/history*', timeout=12_000):
        page.evaluate('() => window.__testSockets.at(-1).close()')
    # The live append below is later than the history request. Let its saved address arrive first in one order.
    if early_receipt:
        wire.publish(0, receipt)
    wire.publish(0, source[0])
    target = page.locator(f'{FEED} > .chat-bubble[data-pending-row={json.dumps(receipt["pending_row"])}]')
    body = target.locator('.message')
    expect(body.locator('code.hljs .hljs-keyword')).to_have_text('const')
    field = page.locator('#chat-input')
    field.fill(DRAFT)
    field.evaluate('el => { el.blur(); el.setSelectionRange(7, 14); }')
    select_passage(body, 'prism', 7)
    page.evaluate(_SETTLE_TWO_FRAMES)
    expect_passage(page, 'prism', 7)
    if early_receipt:
        expect_address(page, receipt)
        expect(page.locator(QUOTE)).to_be_visible()
    else:
        expect(page.locator(QUOTE)).to_have_count(0)
    assert not target.get_attribute('data-reply-author')
    assert len(history_reads) == 1
    history_reads[0].fulfill(json=wire.history_page())
    if not early_receipt:
        expect(addressed(page, receipt)).to_have_attribute('data-reply-author', 'Optics observer')
        assert not target.get_attribute('data-row-address'), 'history now has a separate copy; the save has not landed'
        expect(page.locator(QUOTE)).to_have_count(0)
        wire.publish(0, receipt)
    expect(target).to_have_attribute('data-reply-author', 'Optics observer')
    expect_address(page, receipt)
    expect(body).to_have_attribute('data-reply-body', '')
    expect(body.locator('code.hljs .hljs-keyword')).to_have_text('const')
    expect(page.locator(QUOTE)).to_be_visible()
    expect_passage(page, 'prism', 7)
    page.get_by_role('button', name='Reply to quote', exact=True).click()
    expect(page.locator('.chat-quote--composer .chat-quote-author')).to_have_text('Optics observer')
    send_staged(wire, page, receipt, 'prism', excerpt={'text': 'prism', 'start_utf16': 7})


@pytest.mark.parametrize('shell_ui', ['webkit', 'chromium'], indirect=True)
def test_first_placed_system_warning_enables_its_open_reply_from_history(shell_ui):
    from playwright.sync_api import expect

    wire = Wire(shell_ui)
    page = wire.open(shell_ui['page'])
    page.locator('#chat-input').fill(DRAFT)
    task_id = 'first-model-step'
    words = '💬 ⚠️ Example answered instead of the requested model.'
    live, saved, receipt = row(5, words, stream='progress', role='system', system_type='host_progress',
                               task_id=task_id, is_progress=True, narration=False, card_row='timeline',
                               card_row_id=f'{task_id}:model_substitution:requested')
    saved['history_position'] = {'source': 'progress', 'offset': 5}
    saved.update(reply_author_label='System', reply_author_default=True)
    card = page.locator(f'{FEED} .chat-live-card[data-task-id="{task_id}"]')
    history_reads = []
    page.route('**/api/chat/history*', lambda route: history_reads.append(route))
    with page.expect_request('**/api/chat/history*', timeout=12_000):
        page.evaluate('() => window.__testSockets.at(-1).close()')
    wire.publish(0, {'type': 'task_named', 'task_id': task_id, 'suggested_name': 'Inspect the optics bench'})
    expect(card).to_have_count(0)
    wire.publish(0, live)
    wire.publish(0, {'type': 'log', 'data': {**live, 'type': 'send_message', 'chat_row_companion': True}})
    expect(card).to_have_count(1)
    if card.get_attribute('data-expanded') != '1':
        card.locator('[data-live-disclosure]').click()
    target = card.locator('.chat-live-line', has_text='Example answered instead of the requested model.')
    expect(target).to_have_count(1)
    open_menu(page, target)
    reply = page.locator(REPLY)
    expect(reply).to_be_disabled()
    expect(page.locator(MENU).get_by_role('menuitem')).to_have_count(1)
    assert not target.get_attribute('data-row-address')
    old_line, old_reply = target.element_handle(), reply.element_handle()

    # Fill the in-flight history request only. This test never gives the window a WS or lookup receipt.
    wire.history.append(saved)
    assert len(history_reads) == 1
    history_reads[0].fulfill(json=wire.history_page())
    expect_address(page, receipt)
    expect(target).to_have_count(1)
    expect(reply).to_be_enabled()
    expect(reply).to_be_focused()  # the formerly actionless menu can now focus its original first item
    assert old_line.evaluate('(node, address) => node.isConnected && node.dataset.rowAddress === address', receipt['row_address'])
    assert old_reply.evaluate('node => node === document.activeElement && !node.disabled')
    assert not wire.receipts
    pick_and_send(wire, page, receipt, 'answered instead')


@pytest.mark.parametrize('shell_ui', ['chromium'], indirect=True)
@pytest.mark.parametrize('phone', [False, True], ids=['desktop', 'touch'])
def test_late_pause_progress_enables_the_open_line_menu(shell_ui, tmp_path, phone):
    from playwright.sync_api import expect

    wire = Wire(shell_ui)
    wire.wait_for_reader = True
    page = wire.open(shell_ui['new_page'](viewport={'width': 390, 'height': 844}, has_touch=True) if phone else shell_ui['page'])
    page.locator('#chat-input').fill(DRAFT)
    task_id, card = open_named_work(wire, page)
    source, companion = pause_notice(task_id)
    words = source[1]['text']
    target = card.locator('.chat-live-line', has_text=words)
    # The pending CHAT frame comes first, then its marked LOG companion; commit does not re-send content.
    wire.publish(0, source[0])
    expect(target).to_have_count(1)
    expect(target).to_have_attribute('data-pending-row', source[2]['pending_row'])
    assert not target.get_attribute('data-row-address')
    expect(card).to_have_attribute('data-row-address', f'task:{task_id}')
    menu, reply = page.locator(MENU), page.locator(REPLY)
    if phone:
        target.scroll_into_view_if_needed()
        box = target.bounding_box()
        assert box is not None
        touch(page, box['x'] + 8, box['y'] + box['height'] / 2, 500)
    else:
        open_menu(page, target)
    expect(menu).to_be_focused()
    expect(menu).to_have_css('outline-style', 'none')
    if not phone:
        page.keyboard.press('Escape')
        expect(menu).to_have_count(0)
        expect(target).to_be_focused()
        page.keyboard.press('Shift+F10')
        expect(menu).to_be_focused()
        expect(menu).to_have_css('outline-width', '2px')
        expect(menu).to_have_css('outline-style', 'solid')
        assert menu.evaluate("""el => {
            const probe = document.body.appendChild(document.createElement('span'));
            probe.style.color = 'var(--focus-accent-border)';
            const accent = getComputedStyle(probe).color;
            probe.remove();
            return getComputedStyle(el).outlineColor === accent;
        }""")
    expect(menu).to_have_attribute('aria-label', 'Message actions')
    expect(reply).to_be_visible()
    expect(reply).to_be_disabled()
    expect(reply).to_have_attribute('aria-busy', 'true')
    target.evaluate("""(line, selector) => {
        const menu = document.querySelector(selector);
        window.pauseReply = { line, menu, reply: menu.querySelector('[data-row-action="reply"]') };
    }""", MENU)

    evidence = producer_evidence_dir(tmp_path, 'chat-late-reply')
    label = 'chromium-phone-timeline' if phone else 'chromium-timeline'
    page.screenshot(path=evidence / f'{label}-before.png', animations='disabled', timeout=5000)
    wire.publish(0, companion)
    expect(target).to_have_count(1)
    expect(reply).to_be_disabled()  # a LOG companion conveys no saved address
    expect(target.locator('.chat-live-line-repeat:not([hidden])')).to_have_count(0)
    receipt = wire.save(source)
    wire.publish(0, receipt)
    try:
        expect(target).to_have_attribute('data-row-address', receipt['row_address'])
        expect(page.locator(f'{FEED} .chat-live-line', has_text=words)).to_have_count(1)
        expect(reply).to_be_enabled()
        assert target.evaluate('node => node === window.pauseReply.line')
        assert menu.evaluate('node => node === window.pauseReply.menu')
        assert reply.evaluate('node => node === window.pauseReply.reply && !node.hasAttribute("aria-busy")')
    finally:
        page.screenshot(path=evidence / f'{label}-after.png', animations='disabled', timeout=5000)
    reply.click()
    expect(page.locator('.chat-quote--composer .chat-quote-author')).to_have_text('System')
    send_staged(wire, page, receipt, 'The review that was finishing')


@pytest.mark.parametrize('shell_ui', ['chromium'], indirect=True)
def test_identical_rows_keep_separate_addresses_in_both_windows_when_one_receipt_arrives_first(shell_ui):
    from playwright.sync_api import expect

    wire = Wire(shell_ui)
    page = wire.open(shell_ui['page'])
    other = wire.open(shell_ui['new_page']())
    # Physical timestamps and displayed text alone cannot distinguish these two source rows.
    first = proactive(3)
    second = proactive(4, ts=first[0]['ts'])
    assert first[2]['row_address'] != second[2]['row_address'] and first[2]['pending_row'] != second[2]['pending_row']
    for index, view in enumerate((page, other)):
        wire.publish(index, first[0])
        bubbles(view).evaluate('node => {window.firstTwinnedRow = node;}')
    latter = wire.save(second)
    wire.publish(0, latter)  # receipt before its content, unlike the other client
    for index in range(2):
        wire.publish(index, second[0])
    earlier = wire.save(first)
    wire.publish(1, latter)
    for index, view in enumerate((page, other)):
        wire.publish(index, earlier)
        expect(bubbles(view)).to_have_count(2)
        expect_address(view, earlier)
        expect_address(view, latter)
        assert addressed(view, earlier).evaluate('node => node === window.firstTwinnedRow')
        assert addressed(view, latter).evaluate('node => node !== window.firstTwinnedRow')
    for view, receipt in ((page, earlier), (other, latter)):
        view.locator('#chat-input').fill(DRAFT)
        open_menu(view, addressed(view, receipt))
        pick_and_send(wire, view, receipt, WORDS)
    assert [frame['reply_to'] for frame in wire.sent] == [earlier['row_address'], latter['row_address']]


@pytest.mark.parametrize('shell_ui', ['chromium'], indirect=True)
@pytest.mark.parametrize('hidden', [False, True], ids=['lost-receipt', 'hidden'])
def test_pending_reply_recovers_without_another_chat_delivery(shell_ui, hidden):
    from playwright.sync_api import expect

    wire = Wire(shell_ui)
    page = wire.open(shell_ui['page'])
    wire.wait_for_reader = not hidden
    source = proactive(5)
    target = bubbles(page)
    page.locator('#chat-input').fill(DRAFT)
    if hidden:
        wire.publish(0, source[0])
        expect(target).to_have_count(1)
        target.evaluate('node => { window.pendingTarget = node; }')
        # Drive the real page's visibility listener without borrowing the host desktop's window focus.
        page.evaluate("""() => {
            Object.defineProperty(document, 'hidden', { configurable: true, get: () => true });
            document.dispatchEvent(new Event('visibilitychange'));
        }""")
    else:
        # Make the first lookup truly empty: commit only after the wire returned the empty body.
        with page.expect_response(lambda r: '/api/chat/receipts?' in r.url, timeout=12_000) as empty:
            wire.publish(0, source[0])
            expect(target).to_have_count(1)
            target.evaluate('node => { window.pendingTarget = node; }')
            open_menu(page, target)
            expect(page.locator(COPY)).to_be_enabled()
        assert empty.value.json() == {'receipts': [], 'profile_scope': PREVIEW_SCOPE}, 'lookup must precede save'
        assert wire.views[0][2][-1] == ([source[2]['pending_row']], [])
    receipt = wire.save(source)
    if hidden:
        wire.publish(0, receipt)
        page.evaluate("""() => {
            delete document.hidden;
            document.dispatchEvent(new Event('visibilitychange'));
        }""")
    else:
        # Only advertise the committed revision to the independent reader after the save. Main can credit an
        # empty room at its bottom; advertising a future revision on the old page lets it ACK before the save.
        other = shell_ui['new_page']()
        assert other.context is not page.context
        assert wire.main_seen == 0
        wire.prepare_reader(other, receipt['room_revisions']['1'])
        # Observe the real reader's POST and echoed cursor from its first navigation, before the first window
        # receives a nonempty lookup response. The first window has no new content/receipt frame or reconnect.
        wire.let_reader_reopen(other, receipt, navigate=wire.open)
    expect_address(page, receipt, timeout=15_000)
    if not hidden:
        assert len(wire.views[0][1]) == 1, 'the first socket never reconnected'
        assert any(found == [receipt] for _, found in wire.views[0][2])
        expect(page.locator(REPLY)).to_be_enabled()
    else:
        open_menu(page, addressed(page, receipt))
    assert addressed(page, receipt).evaluate('node => node === window.pendingTarget')
    pick_and_send(wire, page, receipt, WORDS)
