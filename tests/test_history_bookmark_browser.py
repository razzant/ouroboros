"""Card lines, receipts and Reviews keep their nodes while a room is read; a room
opened again is found as it was left (DESIGN "History edges", owner 2026-11-03)."""
import json
import pytest

from ouroboros import dialogue_store
from tests._shared import producer_evidence_dir
from tests._task_map_shared import pick_on_map

from tests.test_history_continuity_browser import (
    _bookmark_place, _deep_gesture_history, _nested_full_output_history, _open_nested_full_output, _OFFSET,
)
from tests.test_chat_history_paging_browser import (
    _append, _assert_at_newest, _open, _open_project, _step, _idle, _screenshot, _AT_NEWEST, _FRAMES, _result,
)
from tests.test_chat_history_recovery_browser import _click_project
from tests.test_ui_smoke_playwright import direct_server_with_data as direct_server_with_data

pytestmark = [pytest.mark.ui_browser]



# Every notice the page shows from the page's start is recorded (a timed notice may come and go while a restoration
# settles), so a check reads the whole transaction, not one instant.
_RECORD_NOTICES = """(() => { if (window.__noticeWords) return; window.__noticeWords = [];
    new MutationObserver(() => document.querySelectorAll('#toast-stack .toast-words').forEach(node => {
        if (!node.__recorded) { node.__recorded = true; window.__noticeWords.push(node.textContent); }
    })).observe(document, {childList: true, subtree: true}); })()"""


def _history_words(page, feed):
    """What the room says of its history: its edge (inside the feed's parent) and every notice recorded since the page
    (re)loaded."""
    return page.locator(feed).locator('..').inner_text() + page.evaluate(
        "() => [...(window.__noticeWords || []), ...[...document.querySelectorAll('#toast-stack .toast-words')]"
        ".map(node => node.textContent)].join(' ')")

def _new_page(page):
    page.add_init_script(_RECORD_NOTICES)
    page.reload(wait_until="domcontentloaded", timeout=30_000)
    page.wait_for_function("() => window.__testSockets?.some(socket => socket.readyState === WebSocket.OPEN)")


def _down_to_newest(page, feed, newest):
    """↓ is the one return to the present: a present not loaded is read first, then the room is at its newest message."""
    page.locator('#project-panel .chat-scroll-bottom-btn').click()
    _idle(page, feed)
    page.wait_for_function(f"feed => ({_AT_NEWEST})(feed).gap <= 8", arg=feed, timeout=15_000)
    _assert_at_newest(page, feed, newest)


@pytest.mark.parametrize('browser_engine', ['chromium', 'webkit'])
def test_a_deep_place_with_an_open_review_and_line_returns_as_it_was_left(direct_server_with_data, browser_engine, tmp_path):
    """Read pages back, with a Review attempt and a long line of its card expanded, a Project closed and
    opened again is the same room on that passage: the same nodes, the same disclosures open, no older page
    read again and no approximate place claimed (owner 2026-11-03)."""
    from playwright.sync_api import sync_playwright

    root = direct_server_with_data['data_dir']
    project, _ = _deep_gesture_history(root, narration=' Full retained long narration.' * 6)
    with sync_playwright() as pw:
        browser = getattr(pw, browser_engine).launch(headless=True)
        try:
            page = browser.new_page(viewport={'width': 1280, 'height': 850})
            page.add_init_script(_RECORD_NOTICES)
            _open(page, direct_server_with_data['url'])
            feed = _open_project(page, project)
            card = page.locator(f'{feed} .chat-live-card[data-task-id="deep-review"]')
            for _ in range(8):
                if card.count():
                    break
                _step(page, feed, automatic=True)
            card.wait_for(state='attached')
            _step(page, feed, automatic=True)  # read on past the card's page while it stays mounted
            if card.get_attribute('data-expanded') != '1':
                card.locator(':scope > [data-live-summary-button] [data-live-disclosure]').click()
            card.locator('[data-live-review-summary]').click()
            card.locator('[data-review-group-toggle]').click()
            card.locator('[data-review-facts] > summary').first.click()
            detail = card.locator('[data-review-attempt-detail]').first
            detail.wait_for(state='visible')
            line = card.locator('.chat-live-line.expandable').last
            line.locator('[data-live-line-toggle]').click()
            assert line.get_attribute('data-expanded') == '1' and len(line.inner_text()) > 150
            offset = _bookmark_place(page, detail)
            card.evaluate('node => { window.__keptCard = node; }')
            _screenshot(page, tmp_path, f'reopen-deep-before-{browser_engine}')
            page.locator('#project-panel-close').click()
            page.wait_for_function("() => !document.querySelector('.chat-instance-panel[data-leaving]')")
            before = page.evaluate('() => window.__historyReads.length')
            _click_project(page, project)
            _idle(page, feed)
            reads = page.evaluate('([n, id]) => window.__historyReads.slice(n).filter(r => r.chatId === id).map(r => r.cursor)',
                                  [before, project['chat_id']])
            assert not any(reads), ('the return reads what it missed, no older page again', reads)
            assert card.evaluate('node => node === window.__keptCard'), 'the same card, not a rebuilt one'
            detail.wait_for(state='visible')
            assert line.get_attribute('data-expanded') == '1', 'its disclosures stay open'
            assert abs(detail.evaluate(_OFFSET) - offset) <= 3, 'on the passage it was left at'
            assert 'could not be restored exactly' not in _history_words(page, feed)
            # The positive control: an inexact-return notice that comes and goes is in the record.
            page.evaluate("""async () => { const {showToast} = await import('/static/modules/toast.js');
                showToast('Saved position could not be restored exactly.', 'info', {ttl: 50}); }""")
            page.wait_for_function("() => !document.querySelector('#toast-stack .toast')")
            assert 'could not be restored exactly' in _history_words(page, feed), 'the record saw the notice that left'
            _screenshot(page, tmp_path, f'reopen-deep-after-{browser_engine}')
        finally:
            browser.close()


@pytest.mark.parametrize('browser_engine', ['chromium', 'webkit'])
@pytest.mark.parametrize('theme', ['light', 'dark'])
def test_main_coverage_status_remains_readable_away_from_history_control(direct_server_with_data, browser_engine, theme, tmp_path):
    from playwright.sync_api import sync_playwright

    # Long enough that an owner's bubble (right-aligned since #1998) reaches under the note on the left.
    words = ' '.join(['and the history keeps every message the owner sent across the whole column'] * 3)
    _append(direct_server_with_data['data_dir'], 'chat', [
        {'direction': 'in', 'chat_id': 1, 'ts': '2026-09-01T10:00:00Z',
         'client_message_id': f'main-{index}', 'text': f'Main saved message {index:04d} {words}'} for index in range(1400)])
    with sync_playwright() as pw:
        browser = getattr(pw, browser_engine).launch(headless=True)
        try:
            page = browser.new_page(viewport={'width':1280, 'height':850})
            page.add_init_script(f"localStorage.setItem('ouroboros.theme', '{theme}')")
            _open(page, direct_server_with_data['url'])
            for _ in range(5):
                _step(page, '#chat-messages', automatic=True)
            for width in (1280, 390):
                page.set_viewport_size({'width':width, 'height':850})
                page.locator('#chat-messages').evaluate('n => { n.scrollTop = 0; }')
                page.evaluate(_FRAMES)
                assert not page.locator('#page-chat .chat-page-note').is_visible()
                note = page.locator('#page-chat #chat-messages .chat-load-older .chat-load-older-note')
                assert note.is_visible()
                assert 'Shown messages may have gaps' in note.inner_text()
                box = note.bounding_box()
                assert box['x'] >= 0 and box['x'] + box['width'] <= width + 1
                assert box['y'] >= 0 and box['y'] + box['height'] < 850
                assert page.locator('#page-chat .chat-load-older-note').count() == 1
                _screenshot(page, tmp_path, f'main-history-status-{theme}-{width}-{browser_engine}')
                (tmp_path / f'main-history-status-{theme}-{width}-{browser_engine}.json').write_text(
                    json.dumps({'note': box}, indent=2))
        finally:
            browser.close()


@pytest.mark.parametrize('browser_engine', ['chromium', 'webkit'])
def test_late_latest_cannot_erase_newer_physical_coverage(direct_server_with_data, browser_engine, tmp_path):
    """A late newest read cannot erase a newer one's coverage. A room reads its newest page one read at
    a time (#1954): a reconnect that comes while that read is unanswered waits for it, so the late answer
    lands first and the newer page then moves the window past it. The reader follows the newest message,
    so the window re-anchors on that page with nothing between two chains to disclose; Load more history
    goes on from the newer page through the rows the late read never covered, only older, to the
    beginning (owner decisions 2026-09-14, 2026-10-05)."""
    from datetime import datetime, timedelta, timezone
    from ouroboros.projects_registry import create_project
    from playwright.sync_api import sync_playwright

    root = direct_server_with_data['data_dir']
    project = create_project(root, 'latest-race', name='Latest response race')
    start = datetime(2026, 9, 1, tzinfo=timezone.utc)

    def append(first, last):
        _append(root, 'chat', [{'direction': 'in', 'chat_id': project['chat_id'],
            'ts': (start + timedelta(minutes=index)).isoformat(),
            'client_message_id': f'race-{index}', 'text': f'Race retained message {index:04d}'} for index in range(first, last)])

    append(0, 150)
    with sync_playwright() as pw:
        browser = getattr(pw, browser_engine).launch(headless=True)
        try:
            page = browser.new_page(viewport={'width':1280, 'height':850})
            # The watched room's newest reads, each with when it was asked and when its answer reached the room;
            # the one armed is held until released. Preference reads are counted: a reconnect reads them first.
            page.add_init_script('''(() => {
                const fetch = window.fetch.bind(window);
                window.__prefs = {asked: 0, answered: 0};
                window.__roomLatest = [];
                window.fetch = async (input, init) => {
                    const url = new URL(typeof input === 'string' ? input : input.url, location.href);
                    if (url.pathname === '/api/ui/preferences') {
                        window.__prefs.asked += 1;
                        try { return await fetch(input, init); } finally { window.__prefs.answered += 1; }
                    }
                    const watched = url.pathname === '/api/chat/history' && !url.searchParams.has('cursor')
                        && Number(url.searchParams.get('chat_id')) === window.__watchRoom;
                    const read = watched ? {asked: performance.now(), answered: null} : null;
                    if (read) window.__roomLatest.push(read);
                    const hold = watched && window.__holdLatest;
                    if (hold) window.__holdLatest = false;
                    try {
                        const response = await fetch(input, init);
                        if (hold) {
                            window.__heldLatestBody = await response.clone().json();
                            await new Promise(resolve => { window.__releaseLatest = resolve; });
                        }
                        return response;
                    } finally { if (read) read.answered = performance.now(); }
                };
            })()''')
            _open(page, direct_server_with_data['url'])
            feed = _open_project(page, project)
            append(150, 151)
            page.evaluate('chatId => { window.__watchRoom = chatId; window.__holdLatest = true; }', project['chat_id'])

            def reconnect():
                page.evaluate('''() => {
                    const socket = window.__testSockets.find(s => s.readyState === WebSocket.OPEN);
                    if (!socket) throw new Error('No open socket to reconnect');
                    socket.close();
                }''')

            reconnect()
            page.wait_for_function('() => Boolean(window.__heldLatestBody && window.__releaseLatest)')
            held = page.evaluate('() => window.__heldLatestBody')
            assert held['messages'][-1]['client_message_id'] == 'race-150'
            append(151, 451)
            sockets, prefs = page.evaluate('() => [window.__testSockets.length, window.__prefs.asked]')
            reconnect()
            # Every room on screen hears the open (docked, Main beside the Project too); a room away does not. Each
            # one's preference read precedes its newest-page request (chat.js), so wait for those of the rooms shown.
            shown = page.evaluate('''() => [...document.querySelectorAll('#chat-messages, .chat-messages')]
                .filter(feed => !feed.closest('.chat-instance-panel[hidden], .page:not(.active)')).length''')
            assert shown == 2, 'docked: Main and the Project'
            page.wait_for_function('''([n, p, shown]) => window.__testSockets.length > n
                && window.__testSockets.at(-1).readyState === 1 && window.__prefs.asked >= p + shown
                && window.__prefs.answered === window.__prefs.asked''', arg=[sockets, prefs, shown])
            page.evaluate(_FRAMES)
            asked_while_held = page.evaluate('() => window.__roomLatest.length')
            page.evaluate('() => window.__releaseLatest()')
            newest = page.locator(f'{feed} [data-client-message-id="race-450"]')
            newest.wait_for(state='attached')
            _idle(page, feed)
            latest_reads = page.evaluate('() => window.__roomLatest')
            reads = page.evaluate('id => window.__historyReads.filter(r => r.chatId === id)', project['chat_id'])
            assert asked_while_held == 1, ('the newer reconnect asked nothing while the late read was unanswered',
                                           latest_reads)
            late, *later = latest_reads
            assert later and all(read['asked'] >= late['answered'] for read in later), \
                ('the newer read was asked only after the late one was answered', latest_reads)
            latest = [read for read in reads if not read['cursor']][-1]
            assert latest['body']['messages'][-1]['client_message_id'] == 'race-450', 'the newer read landed last'
            assert newest.count() == 1
            note = page.locator(feed).locator('..').locator('.chat-load-older-note')
            assert 'Shown messages may have gaps' not in note.inner_text() and 'Beginning' not in note.inner_text()
            _screenshot(page, tmp_path, f'latest-race-newest-{browser_engine}')
            button = page.locator(f'{feed} .chat-load-older button')
            assert not button.evaluate('node => node.hidden'), 'the rows behind the newest read are older history'
            walked = page.evaluate('() => window.__historyReads.length')
            for _ in range(6):  # reading on at the top edge goes only older
                if note.inner_text() == 'Beginning of saved history':
                    break
                _step(page, feed, automatic=True)
            assert note.inner_text() == 'Beginning of saved history'
            assert newest.count() == 1 and button.evaluate('node => node.hidden')
            walk = page.evaluate('([n, id]) => window.__historyReads.slice(n).filter(r => r.chatId === id)',
                                 [walked, project['chat_id']])
            assert walk and walk[0]['cursor'] == latest['body']['next_cursor'], ('reading on starts at the newer page',
                                                                               [read['cursor'] for read in walk])
            assert all(read['cursor'] == prior['body']['next_cursor'] for prior, read in zip(walk, walk[1:])), \
                ('every later read is the next older page', [read['cursor'] for read in walk])
            delivered = {row.get('client_message_id') for read in walk for row in read['body']['messages']}
            assert {'race-151', 'race-300'} <= delivered, 'the rows the late read never covered are read'
            _screenshot(page, tmp_path, f'latest-race-filled-{browser_engine}')
            (tmp_path / f'latest-race-reads-{browser_engine}.json').write_text(json.dumps(
                {'held': held, 'reads': page.evaluate('() => window.__historyReads')}, indent=2))
        finally:
            browser.close()


def _bookmark_reconnect(page):
    page.evaluate("""() => {
        const socket = window.__testSockets.find(s => s.readyState === WebSocket.OPEN);
        if (!socket) throw new Error('No open socket to reconnect');
        socket.close();
    }""")


@pytest.mark.parametrize('browser_engine', ['chromium', 'webkit'])
@pytest.mark.parametrize('line_kind', ['receipt', 'narration'])
def test_a_card_line_arrives_with_its_source_page_and_a_return_reads_no_older_page(
        direct_server_with_data, browser_engine, line_kind, tmp_path):
    """A card's older line comes with the older page of the conversation that holds it, not with
    the card's recent progress; a live receipt of the same revision keeps its node and selection
    when the saved row adopts it. Closed and opened again, the room is on the passage it was left
    at and reads no older page; ↓ takes it to its newest message (owner 2026-11-03)."""
    from datetime import datetime, timedelta, timezone
    from ouroboros.merge_receipts import card_row_text, coverage_reading, review_coverage
    from ouroboros.projects_registry import create_project
    from tests.ui_chat_viewport_smoke import _emit_ws_frame
    from playwright.sync_api import sync_playwright

    root = direct_server_with_data['data_dir']
    project = create_project(root, 'source-page', name='Nested reading position')
    cid = project['chat_id']
    start = datetime(2026, 9, 1, 10, tzinfo=timezone.utc)
    stamp = lambda minute: (start + timedelta(minutes=minute)).isoformat()
    # A declared review with no host-observed record: the receipt honestly warns, never reads green.
    declared = {'reviewed_head_sha': 'b' * 40, 'reviewed_base_sha': 'c' * 40, 'scope': 'full', 'verdict': 'PASS'}
    receipt = {'receipt_id': 'source', 'number': 1347, 'revision': 3,
               'outcome': {'status': 'merged', 'merge_sha': 'a' * 40},
               'review': {'declared': declared, 'record': None, 'declared_only': True},
               'coverage': review_coverage(declared, [], 'b' * 40)}
    marker = 'PR #1347 merge:' if line_kind == 'receipt' else 'SOURCE_PAGE_NARRATION'
    text = card_row_text(receipt) if line_kind == 'receipt' else (
        'SOURCE_PAGE_NARRATION. ' + 'The original expanded activity remains readable. ' * 12)
    old = {'chat_id': cid, 'task_id': 'source-owner', 'ts': stamp(1), 'content': text}
    if line_kind == 'receipt':
        old.update(role='system', system_type='host_progress', narration=False,
                   card_row='reviews', card_row_id='merge-receipt:source', card_row_revision=3)
    _append(root, 'progress', [old, *[
        {'chat_id': cid, 'task_id': 'source-filler', 'ts': stamp(index + 2),
         'content': f'Archive activity {index:03d}'} for index in range(80)],
        {'chat_id': cid, 'task_id': 'source-owner', 'ts': stamp(83), 'content': 'RECENT_OWNER_PROGRESS'}])
    _append(root, 'chat', [
        {'chat_id': cid, 'direction': 'in', 'ts': stamp(index),
         'client_message_id': f'source-{index}', 'text': f'Reading context {index:03d}'} for index in range(300)])
    for task in ('source-owner', 'source-filler'):
        _result(root, task, chat_id=cid, project_id=project['id'], result='Completed retained task.',
                merge_receipts=[receipt] if task == 'source-owner' and line_kind == 'receipt' else [])
    with sync_playwright() as pw:
        browser = getattr(pw, browser_engine).launch(headless=True)
        try:
            page = browser.new_page(viewport={'width': 1280, 'height': 850})
            page.add_init_script(_RECORD_NOTICES)
            _open(page, direct_server_with_data['url'])
            feed = _open_project(page, project)
            recent = page.evaluate('id => window.__historyReads.find(r => r.chatId === id).body', cid)
            assert any(row.get('text') == 'RECENT_OWNER_PROGRESS' for row in recent['messages'])
            assert not any(marker in row.get('text', '') for row in recent['messages'])
            card = page.locator(f'{feed} .chat-live-card[data-task-id="source-owner"]')
            if card.get_attribute('data-expanded') != '1':
                card.locator(':scope > [data-live-summary-button] [data-live-disclosure]').click()
            line = card.locator(':scope > [data-live-timeline] > .chat-live-line').filter(has_text=marker)
            if line_kind == 'receipt':
                # A late live receipt already has the same revision as its archive row.
                _emit_ws_frame(page, {**old, 'type': 'chat', 'is_progress': True})
                line.wait_for(state='visible')
                line.evaluate('''n => {
                    window.__sourceLine = n;
                    const range = document.createRange();
                    range.selectNodeContents(n.querySelector('.chat-live-line-title'));
                    getSelection().removeAllRanges(); getSelection().addRange(range);
                    window.__sourceSelection = getSelection().toString();
                }''')
                live_key = line.get_attribute('data-live-line-key')
            _step(page, feed)
            line.wait_for(state='attached')
            supplying = page.evaluate('''({id, marker}) => window.__historyReads.filter(r => r.chatId === id)
                .find(r => r.cursor && r.body?.messages.some(m => m.text?.includes(marker))).body''', {'id': cid, 'marker': marker})
            assert supplying['page_cursor'] != recent['page_cursor']
            source_row = next(row for row in supplying['messages'] if marker in row.get('text', ''))
            source = source_row['history_id']
            if line_kind == 'receipt':
                assert source_row['card_row_revision'] == 3 and source_row['text'] == text
            if line_kind == 'receipt':
                assert line.evaluate('n => n === window.__sourceLine'), 'equal revision adoption keeps the mounted node'
                assert line.get_attribute('data-live-line-key') == live_key
                assert page.evaluate('() => getSelection().toString() === window.__sourceSelection')
                page.evaluate('() => getSelection().removeAllRanges()')
                # A late, lower revision cannot roll back the visible receipt.
                _emit_ws_frame(page, {**old, 'type': 'chat', 'is_progress': True,
                                     'card_row_revision': 2, 'ts': stamp(99), 'content': 'Stale queued receipt'})
                # The retained source above is exact; the known host prefix is display-only. It warns in the
                # receipt's own coverage words (label on the head, sentence below); codes stay in the receipt.
                label, sentence = coverage_reading(receipt)
                assert text.startswith('⚠️ PR #1347 merge:') and text.endswith(f' · {label}\n{sentence}')
                assert all(part in line.inner_text() for part in text.removeprefix('⚠️ ').splitlines())
            else:
                line.locator('[data-live-line-toggle]').click()
                assert line.get_attribute('data-expanded') == '1'
            offset = _bookmark_place(page, line, 1)
            _screenshot(page, tmp_path, f'source-page-{line_kind}-before-{browser_engine}')
            page.locator('#project-panel-close').click()
            before = page.evaluate('() => window.__historyReads.length')
            _click_project(page, project)
            _idle(page, feed)
            reads = page.evaluate('n => window.__historyReads.slice(n)', before)
            (tmp_path / f'source-page-{line_kind}-{browser_engine}.json').write_text(json.dumps({
                'source': source, 'recent': recent, 'supplying': supplying, 'reopen': reads}, indent=2))
            assert not [read['cursor'] for read in reads if read['cursor']], 'the return reads no older page'
            assert abs(line.evaluate(_OFFSET) - offset) <= 3, 'it is on the passage it was left at'
            assert 'could not be restored exactly' not in _history_words(page, feed)
            _screenshot(page, tmp_path, f'source-page-{line_kind}-after-{browser_engine}')
            _down_to_newest(page, feed, 'Reading context 299')
        finally:
            browser.close()


@pytest.mark.parametrize('browser_engine', ['chromium', 'webkit'])
def test_a_moved_newest_window_leaves_a_reader_in_history_in_place_and_a_return_keeps_the_passage(
        direct_server_with_data, browser_engine, tmp_path):
    """300 messages arrive while the reader is on the first page: the reconnect's newest read moves past
    their chain, but a reader in older history is not re-anchored, keeps the passage and keeps the rows
    the newest window let go. Closed and opened again, the room reads no older page and is on that
    passage; ↓ takes it to its newest message (owner 2026-11-03)."""
    from datetime import datetime, timedelta, timezone
    from ouroboros.projects_registry import create_project
    from playwright.sync_api import sync_playwright

    root = direct_server_with_data['data_dir']
    project = create_project(root, 'retained-rebase', name='Retained reading page')
    start = datetime(2026, 9, 1, tzinfo=timezone.utc)

    def append(first, last):
        _append(root, 'chat', [{'direction': 'in', 'chat_id': project['chat_id'],
            'ts': (start + timedelta(minutes=index)).isoformat(),
            'client_message_id': f'rebase-{index}', 'text': f'Rebase retained message {index:04d}'} for index in range(first, last)])

    append(0, 150)
    with sync_playwright() as pw:
        browser = getattr(pw, browser_engine).launch(headless=True)
        try:
            page = browser.new_page(viewport={'width': 1280, 'height': 850})
            page.add_init_script(_RECORD_NOTICES)
            _open(page, direct_server_with_data['url'])
            feed = _open_project(page, project)
            target = page.locator(f'{feed} [data-client-message-id="rebase-50"]')
            offset = _bookmark_place(page, target, 50)
            append(150, 450)
            before = page.evaluate('() => window.__historyReads.length')
            _bookmark_reconnect(page)
            page.wait_for_function('([n, id]) => window.__historyReads.slice(n).some(r => r.chatId === id && r.done)',
                                   arg=[before, project['chat_id']])
            _idle(page, feed)
            page.evaluate(_FRAMES)
            moved = page.evaluate('([n, id]) => window.__historyReads.slice(n).filter(r => r.chatId === id)',
                                  [before, project['chat_id']])
            assert [read['cursor'] for read in moved] == [None], 'one newest read: no re-anchor under a reader in history'
            assert moved[0]['body']['messages'][0]['client_message_id'] == 'rebase-300', 'the newest window moved on'
            assert abs(target.evaluate(_OFFSET) - offset) <= 8
            for kept in ('rebase-0', 'rebase-149', 'rebase-449'):
                assert page.locator(f'{feed} [data-client-message-id="{kept}"]').count() == 1, kept
            _screenshot(page, tmp_path, f'composed-rebase-before-{browser_engine}')
            page.locator('#project-panel-close').click()
            before = page.evaluate('() => window.__historyReads.length')
            _click_project(page, project)
            _idle(page, feed)
            cursors = page.evaluate('n => window.__historyReads.slice(n).filter(r => r.cursor).map(r => r.cursor)', before)
            assert cursors == [], cursors
            assert abs(target.evaluate(_OFFSET) - offset) <= 8, 'on the passage it was left at'
            assert 'could not be restored exactly' not in _history_words(page, feed)
            _screenshot(page, tmp_path, f'composed-rebase-after-{browser_engine}')
            _down_to_newest(page, feed, 'Rebase retained message 0449')
            (tmp_path / f'composed-rebase-reads-{browser_engine}.json').write_text(json.dumps(page.evaluate('() => window.__historyReads'), indent=2))
        finally:
            browser.close()


@pytest.mark.parametrize('browser_engine', ['chromium', 'webkit'])
@pytest.mark.parametrize('line_kind', ['narration', 'full-result'])
def test_a_live_line_keeps_its_node_through_history_adoption_and_reopens_from_its_saved_row(
        direct_server_with_data, browser_engine, line_kind, tmp_path):
    """A live line the reader expanded keeps its node, key and disclosure when its saved row adopts it on
    a reconnect, and when the room is closed and opened again (owner 2026-11-03). A new page opens the
    room at its newest message and replays the line from its saved source (owner decisions 2026-10-05)."""
    from ouroboros.projects_registry import create_project
    from tests.ui_chat_viewport_smoke import _emit_ws_frame
    from playwright.sync_api import sync_playwright

    root = direct_server_with_data['data_dir']
    project = create_project(root, 'live-line-room', name='Live line adoption')
    cid = project['chat_id']
    full = 'Retained full result. ' * 320 + 'COMPOSED_FULL_RESULT_TAIL'
    lineage = {'subagent_task_id': 'adopt-child', 'parent_task_id': 'adopt-parent',
               'root_task_id': 'adopt-parent', 'delegation_role': 'subagent', 'subagent_role': 'History reader'}
    _append(root, 'chat', [
        {'direction': 'in', 'chat_id': cid, 'ts': f'2026-09-01T10:{index:02d}:00Z',
         'client_message_id': f'adopt-{index}', 'text': f'Live line context {index:02d}'} for index in range(60)])
    _append(root, 'progress', [{'chat_id': cid, 'ts': '2026-09-01T10:30:01Z', 'task_id': 'adopt-parent', 'content': 'Parent narration'}]
            if line_kind == 'full-result' else [])
    row = {'chat_id': cid, 'ts': '2026-09-01T10:30:02Z', 'task_id': 'adopt-child', **lineage,
           'subagent_event': 'completed', 'status': 'completed', 'content': 'Child finished',
           'result': full[:4000], 'result_truncated': True} if line_kind == 'full-result' else {
           'chat_id': cid, 'ts': '2026-09-01T10:30:02Z', 'task_id': 'adopt-parent',
           'content': 'Live narration. ' + 'This is retained expanded activity. ' * 10}
    _result(root, 'adopt-parent', chat_id=cid, project_id=project['id'], result='Parent finished.')
    _result(root, 'adopt-child', chat_id=cid, project_id=project['id'], result=full, **lineage)
    with sync_playwright() as pw:
        browser = getattr(pw, browser_engine).launch(headless=True)
        try:
            page = browser.new_page(viewport={'width': 1280, 'height': 850})
            page.add_init_script(_RECORD_NOTICES)
            _open(page, direct_server_with_data['url'])
            feed = _open_project(page, project)
            _emit_ws_frame(page, {**row, 'type': 'chat', 'role': 'assistant', 'is_progress': True})
            parent = page.locator(f'{feed} .chat-live-card[data-task-id="adopt-parent"]')
            if parent.get_attribute('data-expanded') != '1':
                parent.locator(':scope > [data-live-summary-button] [data-live-disclosure]').click()
            owner = page.locator(f'{feed} .chat-live-card[data-task-id="{row["task_id"]}"]')
            if line_kind == 'full-result':  # the line is a helper's: read on its root's map once picked there
                pick_on_map(page, 'adopt-child', within=feed)
            if owner.get_attribute('data-expanded') != '1':
                owner.locator(':scope > [data-live-summary-button] [data-live-disclosure]').click()
            line = owner.locator(':scope > [data-live-timeline] > .chat-live-line.expandable').last
            line.locator('[data-live-line-toggle]').click()
            if line_kind == 'full-result':
                line.get_by_text('COMPOSED_FULL_RESULT_TAIL', exact=False).wait_for(state='visible')
            live_key = line.get_attribute('data-live-line-key')
            assert not live_key.startswith(('history-', 'terminal-')), live_key
            line.evaluate('n => { window.__adoptedLine = n; }')
            _bookmark_place(page, line)
            dialogue_store.append(root, 'progress', row)
            before = page.evaluate('() => window.__historyReads.length')
            _bookmark_reconnect(page)
            page.wait_for_function('n => window.__historyReads.length > n && window.__historyReads.slice(n).every(r => r.done)', arg=before)
            _idle(page, feed)
            assert line.get_attribute('data-live-line-key') == live_key
            assert line.evaluate('n => n === window.__adoptedLine'), 'adoption preserves mounted DOM identity'
            assert line.get_attribute('data-expanded') == '1'
            _bookmark_place(page, line, 1)
            anchor = page.evaluate('''async feed => {
                const {createTimelineAnchors} = await import('/static/modules/chat_render_batch.js');
                return createTimelineAnchors({messagesDiv:document.querySelector(feed), liveCardRecords:new Map()}).serializeTimelineAnchor();
            }''', feed)
            assert anchor['lineKey'] == live_key and anchor['lineExpanded'] is True, anchor
            _screenshot(page, tmp_path, f'composed-{line_kind}-before-{browser_engine}')
            page.locator('#project-panel-close').click()
            page.wait_for_function("() => !document.querySelector('.chat-instance-panel[data-leaving]')")
            _click_project(page, project)
            _idle(page, feed)
            assert line.evaluate('n => n === window.__adoptedLine'), 'a return finds the same line'
            assert line.get_attribute('data-expanded') == '1'
            _new_page(page)  # a cold replay needs a new page: a room left in this one stays whole
            feed = _open_project(page, project)
            _idle(page, feed)
            _assert_at_newest(page, feed, 'Live line context 59')
            assert 'could not be restored exactly' not in _history_words(page, feed)
            for card in (parent, owner):
                if card is owner and line_kind == 'full-result':  # the cold page opens with no helper picked
                    pick_on_map(page, 'adopt-child', within=feed)
                if card.get_attribute('data-expanded') != '1':
                    card.locator(':scope > [data-live-summary-button] [data-live-disclosure]').click()
            assert line.get_attribute('data-live-line-key') != live_key, 'cold replay has its source-owned key'
            line.locator('[data-live-line-toggle]').click()
            assert line.get_attribute('data-expanded') == '1'
            if line_kind == 'full-result':
                line.get_by_text('COMPOSED_FULL_RESULT_TAIL', exact=False).wait_for(state='visible')
                assert full in line.inner_text()
            else:
                assert row['content'].strip() in line.inner_text()
            _screenshot(page, tmp_path, f'composed-{line_kind}-after-{browser_engine}')
        finally:
            browser.close()


@pytest.mark.parametrize('browser_engine', ['chromium', 'webkit'])
def test_a_live_receipt_survives_equal_replay_and_a_reopened_one_takes_only_newer_revisions(
        direct_server_with_data, browser_engine, tmp_path):
    """Live receipts of one revision keep their nodes and keys through a saved replay of the same
    revision. Opened on a new page, the room is at its newest message; its receipts come from
    the saved rows, and live frames update them in place only with a newer revision."""
    from ouroboros.merge_receipts import card_row_text
    from ouroboros.projects_registry import create_project
    from tests.ui_chat_viewport_smoke import _emit_ws_frame
    from playwright.sync_api import sync_playwright

    root = direct_server_with_data['data_dir']
    project = create_project(root, 'receipt-bookmark', name='Receipt reading place')
    cid, task_id = project['chat_id'], 'receipt-owner'
    _append(root, 'chat', [
        {'direction': 'in', 'chat_id': cid, 'ts': f'2026-09-01T10:{index:02d}:00Z',
         'client_message_id': f'receipt-context-{index}', 'text': f'Receipt context {index:02d}'} for index in range(60)])
    _append(root, 'progress', [{'chat_id': cid, 'task_id': task_id, 'ts': '2026-09-01T10:30:00Z',
                                'content': 'Reading the retained pull request.'}])
    receipts = [{'receipt_id': name, 'number': 7, 'revision': 3,
                 'outcome': {'status': 'merged', 'merge_sha': 'c' * 40},
                 'coverage': {'status': 'covers_head', 'gaps': ['Retained receipt detail ' * 14]}}
                for name in ('neighbour', 'reading')]
    _result(root, task_id, chat_id=cid, project_id=project['id'], result='Completed.', merge_receipts=receipts)
    rows = [{'chat_id': cid, 'task_id': task_id, 'ts': '2026-09-01T10:30:01Z',
             'system_type': 'pr_merge_receipt', 'card_row': 'reviews',
             'card_row_id': f"merge-receipt:{receipt['receipt_id']}", 'card_row_revision': 3,
             'narration': False, 'text': card_row_text(receipt)} for receipt in receipts]
    with sync_playwright() as pw:
        browser = getattr(pw, browser_engine).launch(headless=True)
        try:
            page = browser.new_page(viewport={'width': 1280, 'height': 850})
            page.add_init_script(_RECORD_NOTICES)
            _open(page, direct_server_with_data['url'])
            feed = _open_project(page, project)
            for row in rows:
                _emit_ws_frame(page, {**row, 'type': 'chat', 'role': 'system', 'is_progress': True, 'content': row['text']})
            card = page.locator(f'{feed} .chat-live-card[data-task-id="{task_id}"]')
            if card.get_attribute('data-expanded') != '1':
                card.locator(':scope > [data-live-summary-button] [data-live-disclosure]').click()
            result = ':scope > [data-live-timeline] > .chat-live-line.result'
            lines = card.locator(result)
            assert lines.count() == 2, 'same text and time must not merge different receipts'
            line = lines.nth(1)
            # Receipt rows have no individual disclosure; their owning card does.
            assert line.locator('[data-live-line-toggle]').count() == 0
            live_key = line.get_attribute('data-live-line-key')
            assert not live_key.startswith('history-')
            line.evaluate('n => { window.__readingReceipt = n; }')
            _bookmark_place(page, line, 1)
            _append(root, 'progress', rows)
            before = page.evaluate('() => window.__historyReads.length')
            _bookmark_reconnect(page)
            page.wait_for_function('n => window.__historyReads.length > n && window.__historyReads.slice(n).every(r => r.done)', arg=before)
            _idle(page, feed)
            replay = page.evaluate('id => window.__historyReads.filter(r => r.chatId === id).at(-1).body', cid)
            assert [r['card_row_revision'] for r in replay['messages'] if r.get('card_row_id')] == [3, 3]
            source = next(r['history_id'] for r in replay['messages'] if r.get('card_row_id') == rows[1]['card_row_id'])
            assert line.get_attribute('data-source-history-id') == source
            assert line.evaluate('n => n === window.__readingReceipt')
            assert line.get_attribute('data-live-line-key') == live_key
            assert card.get_attribute('data-expanded') == '1'
            _bookmark_place(page, line, 1)
            _screenshot(page, tmp_path, f'receipt-bookmark-before-{browser_engine}')
            _new_page(page)  # a cold replay needs a new page: a room left in this one stays whole
            feed = _open_project(page, project)
            _idle(page, feed)
            _assert_at_newest(page, feed, 'Receipt context 59')
            assert 'could not be restored exactly' not in _history_words(page, feed)
            if card.get_attribute('data-expanded') != '1':
                card.locator(':scope > [data-live-summary-button] [data-live-disclosure]').click()
            assert lines.count() == 2
            # On cold replay both receipts have identical words and time. Follow the saved row, then its key.
            cold_key = card.locator(f'{result}[data-source-history-id="{source}"]').get_attribute('data-live-line-key')
            assert cold_key and cold_key != live_key
            line = card.locator(f'{result}[data-live-line-key="{cold_key}"]')
            neighbour = card.locator(f'{result}:not([data-live-line-key="{cold_key}"])')
            neighbour_node = neighbour.element_handle()
            _screenshot(page, tmp_path, f'receipt-bookmark-after-{browser_engine}')
            evidence = producer_evidence_dir(tmp_path, "history-bookmark", env='HISTORY_UI_EVIDENCE_DIR')
            (evidence / f'receipt-bookmark-{browser_engine}.json').write_text(json.dumps({
                'live_key': live_key, 'cold_key': cold_key,
                'card_expanded': card.get_attribute('data-expanded'),
                'receipt_rows': [r for r in replay['messages'] if r.get('card_row_id')],
            }, indent=2))
            text = line.inner_text()
            assert neighbour.inner_text() == text
            line.evaluate('n => { window.__coldReceipt = n; }')
            for revision in (2, 3):
                _emit_ws_frame(page, {**rows[1], 'type': 'chat', 'role': 'system', 'is_progress': True,
                    'card_row_revision': revision, 'ts': '2026-09-02T00:00:00Z', 'text': 'Stale queued receipt',
                    'content': 'Stale queued receipt'})
                assert line.inner_text() == text
                assert line.evaluate('n => n === window.__coldReceipt')
            _emit_ws_frame(page, {**rows[1], 'type': 'chat', 'role': 'system', 'is_progress': True,
                'card_row_revision': 4, 'ts': '2026-08-01T00:00:00Z',
                'text': rows[1]['text'] + ' Current review evidence.', 'content': rows[1]['text'] + ' Current review evidence.'})
            assert 'Current review evidence.' in line.inner_text()
            assert line.evaluate('n => n === window.__coldReceipt')
            assert neighbour.evaluate('(n, before) => n === before', neighbour_node)
            assert neighbour.inner_text() == text
            assert line.evaluate('(n, other) => Boolean(n.compareDocumentPosition(other) & Node.DOCUMENT_POSITION_FOLLOWING)',
                                 neighbour_node), 'the earlier timestamp moves the same receipt before its neighbour'
            assert card.get_attribute('data-expanded') == '1'
            assert lines.count() == 2
            _screenshot(page, tmp_path, f'receipt-bookmark-newer-{browser_engine}')
        finally:
            browser.close()


# The next history read of room `chatId` (`older`: one with a cursor, else its newest page) is answered by the server and
# then held, its body buffered, until `window.__releaseHeld()`; it is then delivered as a fresh response, so a
# reader's cancellation cannot abort it and only the room's own check of a superseded read can refuse it.
_HOLD_ANSWERED = """({older, chatId}) => {
    const inner = window.fetch;
    window.__held = null;
    window.fetch = async (input, init = {}) => {
        const url = new URL(typeof input === 'string' ? input : input.url, location.href);
        if (url.pathname !== '/api/chat/history' || window.__held || url.searchParams.has('cursor') !== older
                || Number(url.searchParams.get('chat_id') || 1) !== chatId)
            return inner(input, init);
        const {signal: _signal, ...rest} = init;
        const held = window.__held = {status: 0, body: null, released: false};
        const response = await inner(input, rest);
        held.status = response.status; held.body = await response.json();
        await new Promise(resolve => { window.__releaseHeld = resolve; });
        held.released = true;
        const fresh = new Response(JSON.stringify(held.body), {status: held.status, headers: {'Content-Type': 'application/json'}});
        const read = fresh.json.bind(fresh);
        // `delivered`: the room has read the body; whether it lands or is dropped is decided in that continuation.
        fresh.json = () => read().then(body => { held.delivered = true; return body; });
        return fresh;
    };
}"""

# The revisions of Main in each `/api/state` body the page itself reads, recorded as the page's own read resolves:
# the snapshot is applied (app.js `observeMainRevision`) in that continuation, before any later task runs.
_RECORD_STATE = """() => {
    const inner = window.fetch;
    window.__stateRevisions = [];
    window.fetch = async (input, init) => {
        const response = await inner(input, init);
        const url = new URL(typeof input === 'string' ? input : input.url, location.href);
        if (url.pathname !== '/api/state') return response;
        const read = response.json.bind(response);
        response.json = () => read().then(body => { window.__stateRevisions.push(body?.main_visible_revision); return body; });
        return response;
    };
}"""


@pytest.mark.parametrize('browser_engine', ['chromium', 'webkit'])
def test_latest_does_not_wait_for_a_held_older_read_whose_late_page_moves_no_one(
        direct_server_with_data, browser_engine, tmp_path):
    """↓ reaches the loaded present at once while an older page is still being read; that read yields, and its
    late answer, though the server answered it, neither lands nor pulls the reader back nor moves a full output's own
    place (#3601; DESIGN "History edges": ↓ "immediately reaches retained messages' end", "Older loading yields")."""
    from playwright.sync_api import sync_playwright

    project = _nested_full_output_history(direct_server_with_data['data_dir'])
    newest = 'Nested context 199'
    with sync_playwright() as pw:
        browser = getattr(pw, browser_engine).launch(headless=True)
        try:
            page = browser.new_page(viewport={'width': 1280, 'height': 850})
            feed, _child, line, body = _open_nested_full_output(page, direct_server_with_data['url'], project)
            root = page.locator(feed)
            root.evaluate('feed => { feed.scrollTop = 0; }')
            body.evaluate('n => { n.scrollTop = Math.round((n.scrollHeight - n.clientHeight) / 2); }')
            page.evaluate(_FRAMES)
            # Turning back at the top edge reads an older page; the server answers it and the answer is held.
            page.evaluate(_HOLD_ANSWERED, {'older': True, 'chatId': project['chat_id']})
            root.evaluate("feed => feed.dispatchEvent(new WheelEvent('wheel', {deltaY: -1}))")
            page.wait_for_function('() => Boolean(window.__held?.body && window.__releaseHeld)')
            held = page.evaluate('() => window.__held')
            assert held['status'] == 200 and held['body']['messages'], held
            sentinel = held['body']['messages'][0]['text']
            assert sentinel.startswith('Nested context ') and sentinel not in root.text_content(), sentinel
            before = {'body': body.evaluate('n => n.scrollTop'), 'line': line.evaluate(_OFFSET)}
            page.locator('#project-panel-body .chat-scroll-bottom-btn').click()
            page.wait_for_function(f"feed => ({_AT_NEWEST})(feed).gap <= 8", arg=feed, timeout=5_000)
            assert page.evaluate('() => !window.__held.released'), 'the present is reached while the older read is held'
            moved = _assert_at_newest(page, feed, newest)
            page.evaluate('() => window.__releaseHeld()')
            page.wait_for_function('() => window.__held.delivered === true')
            _idle(page, feed)
            page.evaluate(_FRAMES)  # a page that landed would be drawn within these frames
            after = _assert_at_newest(page, feed, newest)
            box = body.evaluate('n => n.scrollTop')
            (tmp_path / f'latest-yields-{browser_engine}.json').write_text(json.dumps(
                {'before': before, 'moved': moved, 'after': after, 'box': box, 'sentinel': sentinel}, indent=2),
                encoding='utf-8')
            _screenshot(page, tmp_path, f'latest-moves-at-once-{browser_engine}')
            assert page.evaluate('() => window.__held.released')
            assert sentinel not in root.text_content(), ('the superseded older page was drawn', sentinel)
            # Exact: a dropped page draws nothing, so the newest row's geometry is the same layout, not a near one.
            assert after['top'] == moved['top'] and after['gap'] == moved['gap'], (moved, after)
            assert abs(box - before['body']) <= 2, ('the late older page leaves the full output where it was', before, box)
        finally:
            browser.close()


def _main_full_output_near_end(root, card_after=185):
    """Main's own history: 200 saved messages and, near their end, a subagent line whose fetched full output scrolls."""
    full = ''.join(f'Retained paragraph {index:03d}. ' + 'The full output stays readable in place. ' * 3 + '\n\n'
                   for index in range(120)) + 'UNIQUE_NESTED_TAIL'
    lineage = {'subagent_task_id': 'nested-child', 'parent_task_id': 'nested-parent',
               'root_task_id': 'nested-parent', 'delegation_role': 'subagent', 'subagent_role': 'Archive reader'}

    def minute(index):
        return f'2026-09-01T{10 + index // 60:02d}:{index % 60:02d}'
    at = minute(card_after)
    _append(root, 'chat', [{'direction': 'in', 'chat_id': 1, 'ts': f'{minute(index)}:00Z',
                            'client_message_id': f'nested-{index}', 'text': f'Nested context {index:03d}'}
                           for index in range(200)])
    _append(root, 'progress', [
        {'chat_id': 1, 'ts': f'{at}:30Z', 'task_id': 'nested-parent', 'content': 'Parent narration'},
        {'chat_id': 1, 'ts': f'{at}:31Z', 'task_id': 'nested-child', **lineage, 'subagent_event': 'completed',
         'status': 'completed', 'content': 'Child finished', 'result': full[:4000], 'result_truncated': True}])
    _result(root, 'nested-parent', chat_id=1, result='Parent finished.')
    _result(root, 'nested-child', chat_id=1, result=full, **lineage)


_MAIN_OFFSET = "n => n.getBoundingClientRect().top - document.querySelector('#chat-messages').getBoundingClientRect().top"
# One wheel may move a box over several frames (WebKit on Linux animates it): a position is read once it has stopped.
_SCROLL_AT_REST = """n => new Promise(done => {
    let last = n.scrollTop, still = 0;
    const step = () => {
        if (n.scrollTop === last) still += 1; else { last = n.scrollTop; still = 0; }
        if (still >= 8) done(last); else requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
})"""


@pytest.mark.parametrize('browser_engine', ['chromium', 'webkit'])
def test_a_wheel_inside_a_box_supersedes_a_landing_still_reading_and_its_late_answer_moves_no_one(
        direct_server_with_data, browser_engine, tmp_path):
    """Main pressed again while unread messages are still being read (a reconnect's catch-up, held) lands on its newest
    arrival once that read answers (chat.js `showLatest({arrive: true})`, the waiting claim ↓ draws busy). A physical
    wheel inside a full output meanwhile scrolls the box and keeps the feed where it is, and the late answer then
    neither moves the passage nor jumps to the arrivals (DESIGN "History edges": "New reading gestures, even in
    bounded boxes, ... supersede pending ↓"; chat_reading_position.js, the nested gesture's cancel). A plain ↓ press
    moves at once (chat.js `if (!arrive || !needed) follow()`), so its wait leaves nothing late for a box to cancel."""
    from playwright.sync_api import sync_playwright

    data = direct_server_with_data['data_dir']
    _main_full_output_near_end(data)
    feed = '#chat-messages'
    with sync_playwright() as pw:
        browser = getattr(pw, browser_engine).launch(headless=True)
        try:
            page = browser.new_page(viewport={'width': 1280, 'height': 850})
            _open(page, direct_server_with_data['url'])
            child = page.locator(f'{feed} .chat-live-card[data-task-id="nested-child"]')
            for card in (page.locator(f'{feed} .chat-live-card[data-task-id="nested-parent"]'), child):
                card.wait_for(state='attached')
                if card is child:  # a helper is read on its root's map once picked there
                    pick_on_map(page, 'nested-child', within=feed)
                if card.get_attribute('data-expanded') != '1':
                    card.locator(':scope > [data-live-summary-button] [data-live-disclosure]').click()
            line = child.locator(':scope > [data-live-timeline] > .chat-live-line.expandable')
            line.locator('[data-live-line-toggle]').click()
            body = line.locator(':scope > .chat-live-line-body-full')
            body.get_by_text('UNIQUE_NESTED_TAIL', exact=False).wait_for(state='attached')
            root = page.locator(feed)
            line.evaluate('n => n.scrollIntoView({block: "center"})')
            body.evaluate('n => { n.scrollTop = Math.round((n.scrollHeight - n.clientHeight) / 3); }')
            page.evaluate(_FRAMES)
            # Replies saved while the room is disconnected (no live notice); its catch-up read is answered and held.
            page.evaluate(_HOLD_ANSWERED, {'older': False, 'chatId': 1})
            page.evaluate(_RECORD_STATE)
            for index in range(40):
                dialogue_store.append(data, 'chat', {'direction': 'out', 'chat_id': 1, 'ts': f'2026-09-01T14:{index:02d}:00Z',
                                                     'text': f'Late arrival {index:02d}'}, feed=True, emit_live=False)
            unread_revision = page.request.get(direct_server_with_data['url'] + '/api/state').json()['main_visible_revision']
            page.evaluate('() => window.__testSockets.find(s => s.readyState === WebSocket.OPEN).close()')
            page.wait_for_function('() => Boolean(window.__held?.body && window.__releaseHeld)', timeout=30_000)
            # Pressing Main lands only once Main counts as unread: wait for the page's own read of that revision.
            page.wait_for_function('r => window.__stateRevisions.some(seen => seen >= r)', arg=unread_revision,
                                   timeout=30_000)
            assert any(row.get('text') == 'Late arrival 39' for row in page.evaluate('() => window.__held.body.messages'))
            page.locator('#primary-sidebar [data-nav-page="chat"]').click()
            page.evaluate(_FRAMES)
            assert page.locator('#chat-scroll-bottom').get_attribute('aria-busy') == 'true', 'the landing waits for its read'
            rect, frame = body.bounding_box(), root.bounding_box()
            assert rect['y'] >= frame['y'] and rect['y'] + 80 <= frame['y'] + frame['height'], (rect, frame)
            page.mouse.move(rect['x'] + rect['width'] / 2, rect['y'] + 40)  # no earlier wheel: this one starts a burst
            before = {'body': body.evaluate('n => n.scrollTop'), 'line': line.evaluate(_MAIN_OFFSET)}
            page.mouse.wheel(0, 240)
            page.wait_for_function('([n, top]) => n.scrollTop > top', arg=[body.element_handle(), before['body']],
                                   timeout=5_000)
            read = {'body': body.evaluate(_SCROLL_AT_REST), 'line': line.evaluate(_MAIN_OFFSET)}
            assert read['body'] > before['body'] and abs(read['line'] - before['line']) <= 1, (before, read)
            page.evaluate('() => window.__releaseHeld()')
            page.wait_for_function("feed => document.querySelector(feed).textContent.includes('Late arrival 39')",
                                   arg=feed, timeout=15_000)
            page.wait_for_function("() => document.querySelector('#chat-scroll-bottom').getAttribute('aria-busy') !== 'true'",
                                   timeout=15_000)
            page.evaluate(_FRAMES)  # a late follow lands within followAfterLayout's two animation frames
            after = {'body': body.evaluate('n => n.scrollTop'), 'line': line.evaluate(_MAIN_OFFSET),
                     'gap': root.evaluate('n => n.scrollHeight - n.scrollTop - n.clientHeight')}
            (tmp_path / f'box-supersedes-landing-{browser_engine}.json').write_text(
                json.dumps({'before': before, 'read': read, 'after': after}, indent=2), encoding='utf-8')
            _screenshot(page, tmp_path, f'box-supersedes-landing-{browser_engine}')
            assert after['gap'] > 200, ('the superseded landing must not jump to the late arrivals', after)
            assert abs(after['line'] - read['line']) <= 8 and abs(after['body'] - read['body']) <= 2, (read, after)
        finally:
            browser.close()


def _retained_room(root, slug, count, **quiz):
    """A deep Project whose composer will hold a staged file, so hiding keeps its instance."""
    from datetime import datetime, timedelta, timezone
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.task_results import write_task_result

    project = create_project(root, slug, name=slug.replace('-', ' ').title())
    start = datetime(2026, 9, 1, tzinfo=timezone.utc)
    _append(root, 'chat', [{'direction': 'in', 'chat_id': project['chat_id'], 'client_message_id': f'{slug}-{index}',
        'ts': (start + timedelta(minutes=index)).isoformat(), 'text': f'{slug} message {index:04d}. Reading an older discussion.'}
        for index in range(count)])
    if quiz:
        bind_task_to_project(root, 'continuity-question', project['id'], project['chat_id'], origin={'absent': 'system'})
        write_task_result(root, 'continuity-question', 'completed', project_id=project['id'], chat_id=project['chat_id'], owner_quiz=quiz)
    return project


def _stage_file(page):
    panel = page.locator('#project-panel')
    panel.locator('.chat-file-input-hidden').set_input_files([{'name': 'kept.txt', 'mimeType': 'text/plain', 'buffer': b'kept'}])
    panel.locator('.attach-name').filter(has_text='kept.txt').wait_for()


_GAP = 'n => n.scrollHeight - n.scrollTop - n.clientHeight'


@pytest.mark.parametrize('browser_engine', ['chromium', 'webkit'])
def test_a_room_kept_with_a_staged_file_returns_to_its_passage_and_follows_replies_from_the_end(direct_server_with_data, browser_engine, tmp_path):
    """Read pages back, a room whose composer holds a staged file is hidden, not destroyed; opened again
    it is on that passage, reads no older page again and keeps the file; from ↓ on it follows a new
    reply (owner 2026-11-03)."""
    from playwright.sync_api import sync_playwright
    from tests.ui_chat_viewport_smoke import _emit_ws_frame

    project = _retained_room(direct_server_with_data['data_dir'], 'kept-room', 1200)
    with sync_playwright() as pw:
        browser = getattr(pw, browser_engine).launch(headless=True)
        try:
            page = browser.new_page(viewport={'width': 1280, 'height': 850})
            _open(page, direct_server_with_data['url'])
            feed = _open_project(page, project)
            for _ in range(3):
                _step(page, feed, automatic=True)
            target = page.locator(f'{feed} [data-client-message-id="kept-room-650"]')
            offset = _bookmark_place(page, target, 80)
            _stage_file(page)
            page.locator('#project-panel-close').click()
            page.locator('.chat-instance-panel[data-pending-work="1"]').wait_for(state='attached')
            assert page.locator('.chat-instance-panel[data-pending-work="1"]').count() == 1
            before = page.evaluate('() => window.__historyReads.length')
            _click_project(page, project)
            _idle(page, feed)
            cursors = page.evaluate('n => window.__historyReads.slice(n).filter(r => r.cursor).map(r => r.cursor)', before)
            assert cursors == [], 'no older page is read again'
            assert abs(target.evaluate(_OFFSET) - offset) <= 8, 'on the passage it was left at'
            assert page.locator('#project-panel .attach-name').filter(has_text='kept.txt').count() == 1
            page.locator('#project-panel .chat-scroll-bottom-btn').click()
            # Latest may read a fresh window after the room's return reconciliation.
            # Its response, not two animation frames, makes the present ready to land.
            _idle(page, feed)
            _assert_at_newest(page, feed, 'kept-room message 1199')
            _emit_ws_frame(page, {'type': 'chat', 'chat_id': project['chat_id'], 'role': 'assistant',
                                  'content': 'LIVE_REPLY_AFTER_REOPEN', 'ts': '2026-09-27T22:00:00Z'})
            page.evaluate(_FRAMES)
            _screenshot(page, tmp_path, f'kept-room-reopen-{browser_engine}')
            assert page.locator(feed).get_by_text('LIVE_REPLY_AFTER_REOPEN', exact=True).count() == 1
            assert page.locator(feed).evaluate(_GAP) <= 8, 'the reopened room keeps following the present'
        finally:
            browser.close()


@pytest.mark.parametrize('browser_engine', ['chromium', 'webkit'])
def test_plain_reopen_voids_a_hidden_rooms_held_question_reveal(direct_server_with_data, browser_engine, tmp_path):
    """A reveal still awaiting detail when its retained room hid cannot move or focus a later plain reopen."""
    from playwright.sync_api import sync_playwright
    from tests.test_history_continuity_browser import _FAULT

    project = _retained_room(direct_server_with_data['data_dir'], 'held-reveal', 400, addressed={
        'quiz_id': 'addressed', 'state': 'expired_terminal', 'question': 'ADDRESSED_QUESTION',
        'options': ['Yes', 'No'], 'option_details': ['Proceed', 'Wait'], 'asked_at': '2026-09-01T02:00:00Z'})
    ask = """project => window.dispatchEvent(new CustomEvent('ouro:open-project', {
        detail: {project, task_id: 'continuity-question', quiz_id: 'addressed'}}))"""
    in_quiz = "() => Boolean(document.activeElement?.closest('[data-quiz-id=\"addressed\"]'))"
    with sync_playwright() as pw:
        browser = getattr(pw, browser_engine).launch(headless=True)
        try:
            page = browser.new_page(viewport={'width': 1280, 'height': 850})
            page.add_init_script(f'({_FAULT})()')
            _open(page, direct_server_with_data['url'])
            feed = _open_project(page, project)
            _stage_file(page)
            ids = page.locator(f'{feed} [data-client-message-id]').evaluate_all('ns => ns.map(n => n.dataset.clientMessageId)')
            target = page.locator(f'{feed} [data-client-message-id="{ids[len(ids) // 2]}"]')
            _bookmark_place(page, target, 80)
            page.locator('#project-panel-close').click()
            page.evaluate('() => { window.__holdQuestion = true; }')
            page.evaluate(ask, project)
            page.wait_for_function('() => Boolean(window.__releaseQuestion)')
            page.locator('#project-panel-close').click()
            page.locator('.chat-instance-panel[data-pending-work="1"]').wait_for(state='attached')
            assert page.locator('.chat-instance-panel[data-pending-work="1"]').count() == 1
            _click_project(page, project)
            _idle(page, feed)
            page.evaluate(_FRAMES)
            before = target.evaluate(_OFFSET)
            with page.expect_response(lambda response: '/api/tasks/continuity-question' in response.url):
                page.evaluate('() => { window.__holdQuestion = false; window.__releaseQuestion(); }')
            page.wait_for_timeout(150)
            page.evaluate(_FRAMES)
            _screenshot(page, tmp_path, f'held-reveal-after-plain-reopen-{browser_engine}')
            assert page.locator(f'{feed} [data-quiz-id="addressed"]').count() == 0
            assert abs(target.evaluate(_OFFSET) - before) <= 8 and not page.evaluate(in_quiz)
            page.evaluate(ask, project)  # a new addressed navigation still owns the viewport
            page.locator(f'{feed} [data-quiz-id="addressed"]').wait_for(state='visible')
            page.wait_for_function(in_quiz)
            _screenshot(page, tmp_path, f'held-reveal-new-reveal-{browser_engine}')
        finally:
            browser.close()
