"""The phone composer and its keyboard on the production SPA, Main and a Project, in WebKit and Chromium.

The visual viewport, touches and pinch are emulated signals into the page's own owners (keyboard_viewport.js focus/height
contract, chat_reading_position.js gestures, chat_input_sizing.js, gesture_tail.js); none of this is a native iPhone
keyboard, IME, autocorrect panel or Telegram client. Uses the static-server/API fixture; never starts the runtime.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

from tests._phone_room_shared import VIEWPORT, facts, history, shot, telegram_sdk
from tests.test_design_system_gate_browser import rest, seed_page, settle
from tests.test_shell_interactions_browser import open_project, shell_ui
from tests.test_subscription_setup_browser import subscription_ui
from tests.ui_chat_viewport_smoke import _CAPTURE_TEST_SOCKET

pytestmark = [pytest.mark.ui_browser]
__all__ = ['shell_ui', 'subscription_ui']

LONG_LINE = 'A saved conversation line that wraps across the narrow phone column. '
WEB = Path(__file__).resolve().parents[1] / 'web'


def phone(ui, *, telegram=True, width=390, height=844):
    page = seed_page({**ui, 'new_page': lambda **options: ui['new_page'](is_mobile=True, **options)}, width, height,
                     telegram=telegram)
    page.add_init_script(VIEWPORT)
    return page


def telegram_phone(ui, *, fullscreen, width=390, height=844):
    """The phone inside Telegram as the sidecar serves it (the host stamp) with the SDK stand-in: fullscreen granted under
    the device's and Telegram's top (47 + 46) and its sides, or refused (expanded: Telegram's own bar is outside the
    page, no insets)."""
    page = phone(ui, telegram=False, width=width, height=height)
    page.add_init_script(telegram_sdk(fullscreen='grant' if fullscreen else 'refuse',
                                      insets={'top': 47, 'bottom': 34, 'left': 20, 'right': 12} if fullscreen else {},
                                      content={'top': 46} if fullscreen else {}))
    html = (WEB / 'index.html').read_text(encoding='utf-8').replace('<html', '<html data-ouroboros-host="telegram"', 1)
    page.route(ui['url'] + '/', lambda route: route.fulfill(content_type='text/html', body=html))
    return page


def room_field(page, project_room):
    if project_room:
        open_project(page)
    field = page.locator('textarea.chat-input:visible' if project_room else '#chat-input')
    field.wait_for(state='visible')
    return field, field.get_attribute('id')


GEOMETRY = """id => {
    const field = document.getElementById(id), area = document.getElementById(id.replace(/input$/, 'input-area'));
    const feed = document.getElementById(id.replace(/input$/, 'messages'));
    const room = feed.closest('.project-panel') || document.getElementById('page-chat');
    return {areaBottom: area.getBoundingClientRect().bottom, field: field.getBoundingClientRect().height,
        top: field.getBoundingClientRect().top, bottom: field.getBoundingClientRect().bottom,
        cap: parseFloat(getComputedStyle(field).maxHeight), feed: feed.clientHeight,
        sideways: feed.scrollWidth - feed.clientWidth, focused: document.activeElement === field,
        keyboard: document.body.classList.contains('keyboard-open'),
        folded: 'folded' in area.querySelector('.chat-input-wrap').dataset,
        room: Math.round(room.getBoundingClientRect().height),
        vvh: Math.ceil(visualViewport.height),
        scrollY: window.scrollY,
        body: document.body.getBoundingClientRect().height};
}"""

FIT = """id => {
    const field = document.getElementById(id), area = document.getElementById(id.replace(/input$/, 'input-area'));
    const feed = document.getElementById(id.replace(/input$/, 'messages'));
    const room = feed.closest('.project-panel') || document.getElementById('page-chat');
    const bar = room.querySelector('.chat-page-header, .project-panel-bar');
    const box = el => el.getBoundingClientRect();
    const shown = el => el.getClientRects().length > 0 && getComputedStyle(el).visibility !== 'hidden'
        && !el.matches('.chat-scroll-bottom-btn:not(.visible)');
    const reached = el => { const r = box(el), x = (r.left + r.right) / 2, y = (r.top + r.bottom) / 2;
        const hit = y < visualViewport.height ? document.elementFromPoint(x, y) : null;
        return Boolean(hit && el.contains(hit)); };
    const name = el => el.getAttribute('aria-label') || el.title || el.textContent.trim().slice(0, 24) || el.className;
    const barControls = [...bar.querySelectorAll('button')].filter(shown);
    const controls = [...barControls, ...area.querySelectorAll(
        '.chat-toolbar-row button:not(.chat-capsule-body *), .chat-text-row button')].filter(shown);
    // How far the room's edge reaches below the bar (style.css "A room's edges": it ends at the capsules, inside it).
    const edge = Math.max(0, Math.round(parseFloat(getComputedStyle(bar.querySelector(':scope > .room-edge[data-edge="tint"]')).height) - box(bar).height));
    const clearTop = Math.max(box(feed).top, box(bar).bottom + edge);
    const clearBottom = Math.min(box(feed).bottom, box(area).top, visualViewport.height);
    const clear = r => r && r.width > 0 && r.height > 0 && r.top >= clearTop - 0.5 && r.bottom <= clearBottom + 0.5;
    const message = [...feed.querySelectorAll('.chat-bubble .message')].filter(shown).at(-1);
    let lastLine;
    for (const walk = document.createTreeWalker(message || feed, NodeFilter.SHOW_TEXT); message && walk.nextNode();) {
        if (!walk.currentNode.textContent.trim()) continue;
        const range = document.createRange();
        range.selectNodeContents(walk.currentNode);
        for (const r of range.getClientRects()) if (r.width && r.height) lastLine = r;
    }
    const bubble = message?.closest('.chat-bubble'), time = bubble?.querySelector('.msg-time');
    const wrap = area.querySelector('.chat-input-wrap');
    return {viewport: visualViewport.height, room: box(room).height, scrollY: window.scrollY,
        barTop: Math.min(...barControls.map(el => box(el).top)),
        clearTop, clearBottom, clearHeight: clearBottom - clearTop, composerTop: box(area).top,
        lastLine: Boolean(clear(lastLine)), foot: Boolean(time?.textContent.trim()) && clear(box(time)),
        underBar: box(feed).top <= box(bar).top + 1, underComposer: box(feed).bottom >= box(area).bottom - 1,
        bottomSeam: bubble ? box(area).top - box(bubble).bottom : null, edge,
        field: box(field).height, fieldTop: box(field).top, cap: parseFloat(getComputedStyle(field).maxHeight),
        send: box(area.querySelector('.chat-send-inline')).bottom,
        composer: box(area).bottom, controls: controls.length, unreached: controls.filter(el => !reached(el)).map(name),
        barUnreached: barControls.filter(el => !reached(el)).map(name),
        folded: 'folded' in wrap.dataset, focused: document.activeElement === field,
        capsules: [...wrap.querySelectorAll('.chat-toolbar-row .chat-capsule-head')].filter(shown).length,
        keyboard: document.body.classList.contains('keyboard-open'), sideways: document.scrollingElement.scrollWidth - innerWidth};
}"""

ROOM_CONTRACT = """({id, rowIndex}) => {
    const field = document.getElementById(id), area = document.getElementById(id.replace(/input$/, 'input-area'));
    const feed = document.getElementById(id.replace(/input$/, 'messages'));
    const room = feed.closest('.project-panel') || document.getElementById('page-chat');
    const bar = room.querySelector('.chat-page-header, .project-panel-bar');
    const row = rowIndex == null ? null : feed.querySelector(`[data-history-id="chat:${rowIndex}"] .message`);
    return {
        room: Math.round(room.getBoundingClientRect().height),
        vvh: Math.ceil(visualViewport.height),
        scrollY: window.scrollY,
        barTop: Math.round(bar.getBoundingClientRect().top),
        areaTop: area.getBoundingClientRect().top,
        areaBottom: area.getBoundingClientRect().bottom,
        field: field.getBoundingClientRect().height,
        cap: parseFloat(getComputedStyle(field).maxHeight),
        edge: feed.scrollHeight - feed.clientHeight - feed.scrollTop,
        lineTop: row ? row.getBoundingClientRect().top : null,
        keyboard: document.body.classList.contains('keyboard-open'),
        rootKeyboard: document.documentElement.classList.contains('keyboard-open'),
        focused: document.activeElement === field,
    };
}"""

# The words read at the band's top (ARCHITECTURE §3.1 "Reading position"). With no word: the first word of the feed's text
# whose line reaches below the bar and its edge, named by its row, text node and offset. With one: where that word is
# drawn now (null once its row no longer says it there).
READ_WORDS = """({id, word}) => {
    const feed = document.getElementById(id.replace(/input$/, 'messages'));
    const bar = (feed.closest('.project-panel') || document.getElementById('page-chat'))
        .querySelector('.chat-page-header, .project-panel-bar');
    const tint = bar.querySelector(':scope > .room-edge[data-edge="tint"]');
    const barBox = bar.getBoundingClientRect();
    const bandTop = Math.max(feed.getBoundingClientRect().top, barBox.bottom
        + (tint ? Math.max(0, Math.round(parseFloat(getComputedStyle(tint).height) - barBox.height)) : 0));
    const box = (node, at, length) => {
        const range = document.createRange();
        range.setStart(node, at); range.setEnd(node, at + length);
        return [...range.getClientRects()].find((r) => r.width && r.height);
    };
    const rows = word ? [feed.querySelector(`[data-history-id="${word.row}"]`)] : feed.querySelectorAll('[data-history-id^="chat:"]');
    for (const row of rows) {
        const message = row?.querySelector('.message');
        if (!message) continue;
        const walk = document.createTreeWalker(message, NodeFilter.SHOW_TEXT);
        for (let n = walk.nextNode(), i = 0; n; n = walk.nextNode(), i++) {
            if (word) {
                if (i !== word.node) continue;
                const same = n.data.slice(word.offset, word.offset + word.text.length) === word.text;
                return same ? box(n, word.offset, word.text.length).top : null;
            }
            for (const m of n.data.matchAll(/\\S+/g)) {
                const r = box(n, m.index, m[0].length);
                if (r && r.bottom > bandTop + 0.5) return {row: row.dataset.historyId, node: i, offset: m.index, text: m[0], top: r.top};
            }
        }
    }
    return null;
}"""


def assert_contract(state, *, vvh, reading_y=None, at_bottom=False, keyboard=None):
    assert state['room'] == vvh and state['vvh'] == vvh, state
    assert state['scrollY'] == 0 and state['barTop'] >= 0 and state['areaBottom'] <= vvh + 1, state
    assert state['keyboard'] == state['rootKeyboard'], state
    if keyboard is not None:
        assert state['keyboard'] is keyboard, state
    if reading_y is not None:
        assert abs(state['lineTop'] - reading_y) <= 2, (state, reading_y)
    if at_bottom:
        assert abs(state['edge']) <= 1.5, state


def loaded_telegram_room(ui, project_room, fullscreen, texts, *, width=390, height=844):
    page = telegram_phone(ui, fullscreen=fullscreen, width=width, height=height)
    page.route('**/api/chat/history**', lambda route: route.fulfill(json=history(texts)))
    page.goto(ui['url'])
    page.wait_for_function('mode => document.documentElement.dataset.telegramFullscreen === mode',
                           arg='active' if fullscreen else 'expanded')
    page.locator('#chat-messages[data-history-hydrated="true"]').wait_for()
    field, field_id = room_field(page, project_room)
    page.locator(f'#{field_id.replace("input", "messages")} [data-history-id="chat:{len(texts) - 1}"]').wait_for()
    page.evaluate('h => window.__viewport(h)', height)
    still(page)
    return page, field, field_id


def room_history(texts, url, addressed):
    """The room's page; ``addressed`` gives each row its physical address in the room the request reads (Main without
    ``chat_id``), as saved rows carry it, so a row offers Reply (chat_reply.js needs an address)."""
    data = history(texts)
    if addressed:
        chat = int(parse_qs(urlparse(url).query).get('chat_id', ['1'])[0])
        for n, row in enumerate(data['messages']):
            row['row_address'] = f"row:{chat}@{row['ts']}#{n:012x}"
    return data


def loaded_browser_room(ui, project_room, texts, *, width=390, height=844, addressed=False, scripts=()):
    page = phone(ui, telegram=False, width=width, height=height)
    for script in scripts:  # a function's source, run before the page's own scripts
        page.add_init_script(f'({script})()')
    page.route('**/api/chat/history**',
               lambda route: route.fulfill(json=room_history(texts, route.request.url, addressed)))
    page.goto(ui['url'])
    page.locator('#chat-messages[data-history-hydrated="true"]').wait_for()
    field, field_id = room_field(page, project_room)
    page.locator(f'#{field_id.replace("input", "messages")} [data-history-id="chat:{len(texts) - 1}"]').wait_for()
    page.evaluate('h => window.__viewport(h)', height)
    still(page)
    return page, field, field_id


def scroll_row_to(page, field_id, row_index, y=200, *, top_anchor=False):
    feed = page.locator('#' + field_id.replace('input', 'messages'))
    feed.dispatch_event('wheel', {'deltaY': -240})
    settle(page)
    selector = f'[data-history-id="chat:{row_index}"]' + ('' if top_anchor else ' .message')
    feed.locator(selector).evaluate(
        '(el, y) => { const f = el.closest("#chat-messages, .chat-messages"); f.scrollTop += el.getBoundingClientRect().top - y; }',
        y,
    )
    still(page)
    assert feed.evaluate('f => f.scrollHeight - f.clientHeight - f.scrollTop') > 48
    return feed.locator(f'[data-history-id="chat:{row_index}"] .message').evaluate('el => el.getBoundingClientRect().top')


def keyboard_room(ui, project_room, fullscreen):
    """A long draft as the keyboard rises to 508 px."""
    page, field, field_id = loaded_telegram_room(ui, project_room, fullscreen, [LONG_LINE * 2] * 12)
    draft = '\n'.join(['A long message draft to be written'] * 15)
    field.fill(draft)
    field.focus()
    page.evaluate('window.__viewport(508)')
    page.wait_for_function("document.body.classList.contains('keyboard-open')")
    for _ in range(3):
        settle(page)
    return page, field, field_id, draft


def still(page):
    """Settled frames, then the room at rest: the capsule row's fold has run its motion (style.css, 300 ms)."""
    for _ in range(3):
        settle(page)
    rest(page)
    settle(page)


LATE_READ = """({id, signal}) => {
    const feed = document.getElementById(id);
    if (signal === 'scroll') { feed.scrollTop -= 40; feed.dispatchEvent(new Event('scroll')); return; }
    const row = feed.querySelector('.chat-bubble .message');
    row.dispatchEvent(new Event('pointerdown', {bubbles: true}));
    row.dispatchEvent(new Event('touchstart', {bubbles: true}));
}"""


# ---- Scenario 1: iOS visual-only open/close, document scroll reset, reader scroll winning, silent restore + tap ----

@pytest.mark.parametrize('telegram', [True, False], ids=['telegram', 'browser'])
@pytest.mark.parametrize('reading', [False, True], ids=['latest', 'reading'])
def test_ios_visual_keyboard_open_close_document_scroll_and_silent_restore_tap(shell_ui, telegram, reading):
    texts = [f'Saved line {i}. ' + LONG_LINE for i in range(28)]
    loader = loaded_telegram_room if telegram else loaded_browser_room
    page, field, field_id = loader(shell_ui, False, True, texts) if telegram else loader(shell_ui, False, texts)
    feed_id = field_id.replace('input', 'messages')
    row_idx = 10 if reading else None
    target_y = scroll_row_to(page, field_id, row_idx, 200) if reading else None
    read_state = lambda: page.evaluate(ROOM_CONTRACT, {'id': field_id, 'rowIndex': row_idx})  # noqa: E731

    draft = '\n'.join(['Keep a long draft.'] * 12)
    field.fill(draft)
    still(page)

    # Simulate WebKit scrolling the document when the visual viewport shrinks on keyboard open.
    page.evaluate("""() => {
        document.body.style.minHeight = '1400px';
        window.scrollTo(0, 240);
        window.__viewport(508);
        window.dispatchEvent(new Event('scroll'));
        document.body.style.minHeight = '';
    }""")
    still(page)
    opened = read_state()
    assert_contract(opened, vvh=508, reading_y=target_y, at_bottom=not reading, keyboard=True)

    # Reader's own scroll while typing wins over earlier anchors across subsequent viewport resizes.
    if reading:
        moved_y = page.evaluate("""({feedId, rowIdx}) => {
            const feed = document.getElementById(feedId);
            feed.scrollTop -= 50;
            feed.dispatchEvent(new Event('scroll'));
            return feed.querySelector(`[data-history-id="chat:${rowIdx}"] .message`).getBoundingClientRect().top;
        }""", {'feedId': feed_id, 'rowIdx': row_idx})
        still(page)
        page.evaluate('window.__viewport(480)')
        still(page)
        after_reader_move = read_state()
        assert_contract(after_reader_move, vvh=480, reading_y=moved_y, keyboard=True)
        target_y = moved_y

    # Silent restore within the settle window reconciles automatically with no tap needed.
    page.clock.install()
    field.blur()
    settle(page)
    page.evaluate('window.__viewport(844, false)')
    page.clock.run_for(300)
    still(page)
    settled_close = read_state()
    assert_contract(settled_close, vvh=844, reading_y=target_y, at_bottom=not reading, keyboard=False)

    # Late silent restore after the settle window (the black-strip bug): waits quietly without timers until a tap,
    # then reconciles on the first tap and stops listening.
    field.focus()
    page.evaluate('window.__viewport(508)')
    settle(page)
    page.clock.run_for(300)
    still(page)
    assert_contract(read_state(), vvh=508, reading_y=target_y, at_bottom=not reading, keyboard=True)
    field.blur()
    still(page)
    page.clock.run_for(400)
    still(page)
    reads_after_settle = page.evaluate('window.__viewportReads()')
    page.clock.run_for(400)
    assert page.evaluate('window.__viewportReads()') == reads_after_settle, 'no background polling after settle'
    page.evaluate('window.__viewport(844, false)')
    stale = read_state()
    assert stale['room'] == 508 and not stale['keyboard'] and not stale['focused']

    page.evaluate(LATE_READ, {'id': feed_id, 'signal': 'touch'})
    still(page)
    restored = read_state()
    reads_after_tap = page.evaluate('window.__viewportReads()')
    page.evaluate(LATE_READ, {'id': feed_id, 'signal': 'touch'})
    settle(page)
    assert page.evaluate('window.__viewportReads()') == reads_after_tap, 'one-shot listener disarms after first tap'
    assert_contract(restored, vvh=844, reading_y=target_y, at_bottom=not reading, keyboard=False)
    assert restored['cap'] == 140 and field.input_value() == draft


# ---- Scenario 2: Android-style paired keyboard open, Back (focus kept), and close ----

@pytest.mark.parametrize('reading', [False, True], ids=['latest', 'reading'])
def test_android_paired_keyboard_open_back_and_close(shell_ui, reading):
    texts = [f'Saved line {i}. ' + LONG_LINE for i in range(28)]
    page, field, field_id = loaded_telegram_room(shell_ui, False, True, texts)
    row_idx = 11 if reading else None
    target_y = scroll_row_to(page, field_id, row_idx, 210) if reading else None
    read_state = lambda: page.evaluate(ROOM_CONTRACT, {'id': field_id, 'rowIndex': row_idx})  # noqa: E731

    draft = '\n'.join(['Paired Android draft line.'] * 12)
    field.fill(draft)
    still(page)

    page.evaluate('window.__layoutViewport(508)')
    still(page)
    assert_contract(read_state(), vvh=508, reading_y=target_y, at_bottom=not reading, keyboard=True)

    # Android Back hides the soft keyboard while the field keeps focus.
    page.evaluate('window.__layoutViewport(844)')
    still(page)
    back = read_state()
    assert back['focused']
    assert_contract(back, vvh=844, reading_y=target_y, at_bottom=not reading, keyboard=False)

    # Tapping the focused field brings the paired keyboard up again, then blur + restore closes it cleanly.
    page.evaluate('window.__layoutViewport(508)')
    still(page)
    assert_contract(read_state(), vvh=508, reading_y=target_y, at_bottom=not reading, keyboard=True)

    field.blur()
    page.evaluate('window.__layoutViewport(844)')
    still(page)
    closed = read_state()
    assert_contract(closed, vvh=844, reading_y=target_y, at_bottom=not reading, keyboard=False)
    assert closed['field'] == closed['cap'] == 140 and field.input_value() == draft


# ---- Scenario 3: Telegram fullscreen <-> expanded while typing and right after blur ----

@pytest.mark.parametrize('kind', ['visual', 'paired'])
@pytest.mark.parametrize('reading', [False, True], ids=['latest', 'reading'])
def test_telegram_fullscreen_and_expanded_while_typing_and_after_blur(shell_ui, kind, reading):
    texts = [f'Saved line {i}. ' + LONG_LINE for i in range(28)]
    page, field, field_id = loaded_telegram_room(shell_ui, False, True, texts)
    feed_id = field_id.replace('input', 'messages')
    row_idx = 12 if reading else None
    target_y = scroll_row_to(page, field_id, row_idx, 200) if reading else None
    read_state = lambda: page.evaluate(ROOM_CONTRACT, {'id': field_id, 'rowIndex': row_idx})  # noqa: E731

    field.fill('Keep my draft across Telegram modes.')
    still(page)
    move = '__viewport' if kind == 'visual' else '__layoutViewport'
    page.evaluate(f'window.{move}(508)')
    still(page)
    assert_contract(read_state(), vvh=508, reading_y=target_y, at_bottom=not reading, keyboard=True)

    # Switch fullscreen -> expanded while typing (Telegram's top chrome takes 84 px of layout height).
    if kind == 'visual':
        page.evaluate("() => { window.__tg.exit(); window.__layoutViewport(760, false); window.__viewport(424, false);"
                      " window.dispatchEvent(new Event('resize')); visualViewport.dispatchEvent(new Event('resize')); }")
    else:
        page.evaluate("() => { window.__tg.exit(); window.__layoutViewport(424); }")
    still(page)
    assert page.evaluate('document.documentElement.dataset.telegramFullscreen') == 'expanded'
    assert_contract(read_state(), vvh=424, reading_y=target_y, at_bottom=not reading, keyboard=True)

    # Switch expanded -> fullscreen while typing.
    if kind == 'visual':
        page.evaluate("() => { window.__tg.enter(); window.__layoutViewport(844, false); window.__viewport(508, false);"
                      " window.dispatchEvent(new Event('resize')); visualViewport.dispatchEvent(new Event('resize')); }")
    else:
        page.evaluate("() => { window.__tg.enter(); window.__layoutViewport(508); }")
    still(page)
    assert page.evaluate('document.documentElement.dataset.telegramFullscreen') == 'active'
    assert_contract(read_state(), vvh=508, reading_y=target_y, at_bottom=not reading, keyboard=True)

    # Right after blur, Telegram leaves fullscreen and silently restores expanded's 760 px height before a tap.
    page.clock.install()
    field.blur()
    still(page)
    page.clock.run_for(40)
    page.evaluate("() => { window.__tg.exit(); }")
    still(page)
    page.clock.run_for(350)
    still(page)
    page.evaluate(f'window.{move}(760, false)')
    page.evaluate(LATE_READ, {'id': feed_id, 'signal': 'touch'})
    still(page)
    restored = read_state()
    air = page.evaluate("getComputedStyle(document.getElementById('chat-input-area')).paddingTop")
    assert_contract(restored, vvh=760, reading_y=target_y, at_bottom=not reading, keyboard=False)
    assert air == '24px' and field.input_value() == 'Keep my draft across Telegram modes.'


# ---- Scenario 4: Rotation while typing, and bfcache return after rotation ----

@pytest.mark.parametrize('first', ['layout', 'visual'])
def test_rotation_while_typing_and_bfcache_return_after_rotation(shell_ui, first):
    texts = [f'Saved line {i}. ' + LONG_LINE for i in range(28)]
    page, field, field_id = loaded_telegram_room(shell_ui, False, True, texts, width=375, height=667)
    row_idx = 12
    scroll_row_to(page, field_id, row_idx, 8, top_anchor=True)
    # The place kept is the words read at the band's top: row 12's last line at 375 px, partly under the bar's edge. Each
    # width wraps the row anew (three lines at 375 px, two at 667 px), so its text top moves while those words stay where
    # they were seen; keeping the text top instead would put them under the bar.
    word = page.evaluate(READ_WORDS, {'id': field_id, 'word': None})
    assert word and word['row'] == f'chat:{row_idx}', word
    target_y = word['top']

    def read_state():
        state = page.evaluate(ROOM_CONTRACT, {'id': field_id, 'rowIndex': row_idx})
        state['lineTop'] = page.evaluate(READ_WORDS, {'id': field_id, 'word': word})
        assert state['lineTop'] is not None, (state, word)
        return state

    draft = 'This draft survives rotation and bfcache.'
    field.fill(draft)
    page.evaluate('window.__viewport(400)')
    still(page)
    assert_contract(read_state(), vvh=400, reading_y=target_y, keyboard=True)

    # Rotate portrait (375x667, vv=400) -> landscape (667x375, vv=200) with layout/visual arriving in either order.
    if first == 'visual':
        page.evaluate('window.__viewport(200)')
        settle(page)
    else:
        page.evaluate('window.__layoutViewport(375, false); window.__viewport(400, false);')
    page.set_viewport_size({'width': 667, 'height': 375})
    page.evaluate("""first => {
        const old = visualViewport.height;
        window.__layoutViewport(375, false);
        window.__viewport(old, false);
        window.dispatchEvent(new Event('orientationchange'));
        window.dispatchEvent(new Event('resize'));
        if (first === 'layout') window.__viewport(200);
    }""", first)
    still(page)
    assert_contract(read_state(), vvh=200, reading_y=target_y, keyboard=True)

    # Rotate back to portrait with the keyboard hidden while keeping focus, then open again.
    page.evaluate('window.__layoutViewport(667, false)')
    page.set_viewport_size({'width': 375, 'height': 667})
    page.evaluate("() => { window.__layoutViewport(667); window.dispatchEvent(new Event('orientationchange')); }")
    still(page)
    assert_contract(read_state(), vvh=667, reading_y=target_y, keyboard=False)
    page.evaluate('window.__viewport(400)')
    still(page)
    assert_contract(read_state(), vvh=400, reading_y=target_y, keyboard=True)

    # Cached in portrait while keyboard was closing, rotated silently to landscape (667x375), then shown from bfcache.
    field.blur()
    still(page)
    page.evaluate("window.dispatchEvent(new PageTransitionEvent('pagehide', {persisted: true}))")
    page.evaluate('window.__layoutViewport(375, false)')
    page.set_viewport_size({'width': 667, 'height': 375})
    still(page)
    page.evaluate("() => { window.__layoutViewport(375, false); window.dispatchEvent(new PageTransitionEvent('pageshow', {persisted: true})); }")
    still(page)
    cached_return = read_state()
    assert_contract(cached_return, vvh=375, reading_y=target_y, keyboard=False)
    assert field.input_value() == draft


def test_paired_keyboard_rotation_keeps_keyboard_open_and_last_line_visible(shell_ui):
    texts = [f'Message {i}. One short line.' for i in range(30)] + ['Last message.']
    page, field, field_id = loaded_telegram_room(shell_ui, False, False, texts, width=360, height=640)
    field.fill('One-line draft.')
    page.evaluate('window.__layoutViewport(380)')
    still(page)
    assert page.evaluate(FIT, field_id)['keyboard'] is True

    # Rotate 360x380 -> 640x180 with the paired keyboard open: composer folds and the newest line stays readable.
    page.evaluate('window.__layoutViewport(180, false)')
    page.set_viewport_size({'width': 640, 'height': 180})
    page.evaluate("""() => {
        window.__layoutViewport(180);
        window.dispatchEvent(new Event('orientationchange'));
        visualViewport.dispatchEvent(new Event('resize'));
    }""")
    still(page)
    rotated = page.evaluate(FIT, field_id)
    assert rotated['room'] == rotated['viewport'] == 180 and rotated['scrollY'] == 0, rotated
    assert rotated['keyboard'] and rotated['folded'] and rotated['lastLine'] and rotated['unreached'] == [], rotated

    # Android Back restores landscape height (640x360) with focus kept, clearing keyboard-open.
    page.evaluate('window.__layoutViewport(360, false)')
    page.set_viewport_size({'width': 640, 'height': 360})
    page.evaluate('window.__layoutViewport(360)')
    still(page)
    restored = page.evaluate(FIT, field_id)
    assert restored['room'] == 360 and restored['focused'] and not restored['keyboard'], restored


TURNED_ROOM = """() => ({room: Math.round(document.getElementById('page-chat').getBoundingClientRect().height),
    window: innerHeight, vvh: getComputedStyle(document.documentElement).getPropertyValue('--vvh').trim(),
    layout: document.documentElement.dataset.layout, keyboard: document.body.classList.contains('keyboard-open'),
    focused: document.activeElement !== document.body})"""


def test_a_late_keyboard_short_viewport_after_a_rotation_leaves_an_unfocused_room_the_whole_window(shell_ui):
    """The device check (iOS 26.5, iPhone 17, Safari): a long draft typed in portrait with the keyboard up, turned to
    landscape where the shell docks and Done closes the keyboard, turned back; WebKit then resized the visual viewport
    late to the keyboard's old 340 px with nothing focused, and the room stayed that short over an empty lower half.
    Nothing focused holds no keyboard: the room takes the whole window. The visual viewport is the emulation's."""
    page, field, _ = loaded_browser_room(shell_ui, False, [LONG_LINE] * 12, width=402, height=714)
    field.fill('\n'.join(['A long draft written in portrait.'] * 6))
    field.focus()
    page.evaluate('window.__viewport(340)')
    page.wait_for_function("document.body.classList.contains('keyboard-open')")
    still(page)
    page.set_viewport_size({'width': 874, 'height': 292})
    page.evaluate("() => { window.dispatchEvent(new Event('orientationchange')); window.__viewport(150); }")
    page.wait_for_function("document.documentElement.dataset.layout === 'docked'")
    field.blur()  # Done in the docked landscape
    page.evaluate('window.__viewport(292)')
    still(page)
    page.set_viewport_size({'width': 402, 'height': 714})
    page.evaluate("() => { window.dispatchEvent(new Event('orientationchange')); window.__viewport(714); }")
    page.wait_for_function("document.documentElement.dataset.layout === 'stack'")
    still(page)
    page.evaluate('window.__viewport(340)')  # the late resize to the keyboard's old height
    still(page)
    turned = page.evaluate(TURNED_ROOM)
    facts(f'turned-back-unfocused-{shell_ui["engine"]}', turned)
    shot(page, f'turned-back-unfocused-{shell_ui["engine"]}')
    assert turned == {'room': 714, 'window': 714, 'vvh': '714px', 'layout': 'stack', 'keyboard': False,
                      'focused': False}, turned


# ---- Scenario 5: Pinch zoom while the keyboard is up ----

def test_pinch_zoom_while_keyboard_is_up_and_silent_restore_after_unpinch(shell_ui):
    texts = [f'Saved line {i}. ' + LONG_LINE for i in range(24)]
    page, field, field_id = loaded_browser_room(shell_ui, False, texts)
    row_idx = 10
    target_y = scroll_row_to(page, field_id, row_idx, 170)
    read_state = lambda: page.evaluate(ROOM_CONTRACT, {'id': field_id, 'rowIndex': row_idx})  # noqa: E731

    field.fill('Zoomed draft.')
    field.focus()
    page.evaluate('window.__viewport(320)')
    page.wait_for_function("document.body.classList.contains('keyboard-open')")
    still(page)
    assert_contract(read_state(), vvh=320, reading_y=target_y, keyboard=True)

    page.evaluate('window.__pinch(true)')
    field.blur()
    settle(page)
    settle(page)
    pinched = read_state()
    assert not pinched['keyboard'] and pinched['room'] == 320, 'a pinch only magnifies without resizing the room'

    # Unpinch while keyboard height still stands, then silent restore + tap recovers full 844 px height and reading place.
    page.evaluate('window.__pinch(false)')
    settle(page)
    page.evaluate('window.__viewport(844, false)')
    page.locator('#chat-messages').dispatch_event('pointerdown')
    still(page)
    assert_contract(read_state(), vvh=844, reading_y=target_y, keyboard=False)


# ---- Scenario 6: Telegram's brief collapse below 100 px on first keyboard open, then silent restore + tap ----

@pytest.mark.parametrize('project_room', [False, True], ids=['main', 'project'])
def test_telegram_brief_collapse_below_100px_then_silent_restore_and_tap(shell_ui, project_room):
    texts = [f'Saved line {i}. ' + LONG_LINE for i in range(24)]
    page, field, field_id = loaded_telegram_room(shell_ui, project_room, True, texts)
    feed_id = field_id.replace('input', 'messages')
    row_idx = 10
    target_y = scroll_row_to(page, field_id, row_idx, 200)
    read_state = lambda: page.evaluate(ROOM_CONTRACT, {'id': field_id, 'rowIndex': row_idx})  # noqa: E731

    field.fill('Keep this draft across collapse.')
    field.focus()
    page.clock.install()
    # Telegram-iOS #2235: first keyboard open collapses visualViewport under 100 px; host_telegram.js blurs + hides keyboard.
    page.evaluate("() => { window.__viewport(60); window.__tg.listeners.get('viewportChanged')?.(); }")
    settle(page)
    page.clock.run_for(350)
    settle(page)
    collapsed = page.evaluate("""id => ({
        focused: document.activeElement === document.getElementById(id),
        keyboard: document.body.classList.contains('keyboard-open'),
        calls: window.__tg.calls.slice(),
    })""", field_id)
    assert not collapsed['focused'] and not collapsed['keyboard'] and 'hideKeyboard' in collapsed['calls'], collapsed

    # Silent restore after settle timer, reconciled by the next tap.
    page.evaluate('window.__viewport(844, false)')
    page.evaluate(LATE_READ, {'id': feed_id, 'signal': 'touch'})
    page.clock.run_for(50)
    settle(page)
    recovered = read_state()
    assert_contract(recovered, vvh=844, reading_y=target_y, keyboard=False)
    assert field.input_value() == 'Keep this draft across collapse.'

    # Subsequent keyboard open works normally.
    field.focus()
    page.evaluate('window.__viewport(508)')
    page.clock.run_for(300)
    assert_contract(read_state(), vvh=508, reading_y=target_y, keyboard=True)


# ---- Scenario 7: A partial restore that pauses and then completes ----

@pytest.mark.parametrize('completion', ['event', 'silent-tap'])
def test_partial_restore_that_pauses_and_then_completes(shell_ui, completion):
    texts = [f'Saved line {i}. ' + LONG_LINE for i in range(26)]
    page, field, field_id = loaded_telegram_room(shell_ui, False, True, texts)
    feed_id = field_id.replace('input', 'messages')
    row_idx = 10
    target_y = scroll_row_to(page, field_id, row_idx, 200)
    read_state = lambda: page.evaluate(ROOM_CONTRACT, {'id': field_id, 'rowIndex': row_idx})  # noqa: E731

    draft = '\n'.join(['Keep a long draft through a paused close.'] * 12)
    field.fill(draft)
    page.evaluate('window.__layoutViewport(508)')
    still(page)
    assert_contract(read_state(), vvh=508, reading_y=target_y, keyboard=True)

    page.clock.install()
    field.blur()
    settle(page)
    page.evaluate('window.__layoutViewport(620)')
    page.clock.run_for(500)  # pauses past the settle timer
    settle(page)
    paused = read_state()
    assert_contract(paused, vvh=620, reading_y=target_y, keyboard=False)
    assert paused['field'] == paused['cap'] == 140

    if completion == 'event':
        page.evaluate('window.__layoutViewport(844)')
    else:
        page.evaluate('window.__layoutViewport(844, false)')
        page.evaluate(LATE_READ, {'id': feed_id, 'signal': 'touch'})
    page.clock.run_for(100)
    settle(page)
    completed = read_state()
    assert_contract(completed, vvh=844, reading_y=target_y, keyboard=False)
    assert completed['field'] == completed['cap'] == 140 and field.input_value() == draft


# ---- Scenario 8: Desktop (fine pointer) and tablet (coarse pointer) window resize with focused field ----

@pytest.mark.parametrize('surface', ['desktop-fine', 'tablet-coarse'])
def test_desktop_and_tablet_window_resize_with_focused_field(shell_ui, surface):
    texts = [f'Saved line {i}. ' + LONG_LINE for i in range(28)]
    coarse = surface == 'tablet-coarse'
    wrapped = {**shell_ui, 'new_page': lambda **opts: shell_ui['new_page'](is_mobile=coarse, **opts)}
    page = seed_page(wrapped, 680 if coarse else 620, 820 if coarse else 844, touch=coarse)
    page.route('**/api/chat/history**', lambda route: route.fulfill(json=history(texts)))
    page.goto(shell_ui['url'])
    page.locator('#chat-messages[data-history-hydrated="true"]').wait_for()
    field, field_id = room_field(page, False)
    still(page)
    row_idx = 12
    target_y = scroll_row_to(page, field_id, row_idx, 8, top_anchor=True)
    read_state = lambda: page.evaluate(ROOM_CONTRACT, {'id': field_id, 'rowIndex': row_idx})  # noqa: E731

    field.fill('Window resize draft.')
    field.focus()
    still(page)

    if surface == 'desktop-fine':
        assert page.evaluate('document.documentElement.dataset.pointer') == 'fine'
        # Vertical-only shrink on a narrow fine-pointer stack window is NEVER keyboard-open.
        page.set_viewport_size({'width': 620, 'height': 480})
        still(page)
        assert_contract(read_state(), vvh=480, reading_y=target_y, keyboard=False)
        # Widening into docked layout uses 100dvh and stays keyboard=False.
        page.set_viewport_size({'width': 1024, 'height': 480})
        still(page)
        docked = read_state()
        assert docked['room'] == 480 and not docked['keyboard'] and docked['scrollY'] == 0
    else:
        assert page.evaluate('document.documentElement.dataset.pointer') == 'coarse'
        # Resizing a coarse-pointer tablet window to another width and height resets focus baseline and fits exact height.
        page.set_viewport_size({'width': 600, 'height': 500})
        still(page)
        assert_contract(read_state(), vvh=500, reading_y=target_y, keyboard=False)
        # Vertical-only shrink at the same width opens, and growing back closes.
        page.set_viewport_size({'width': 600, 'height': 320})
        still(page)
        assert_contract(read_state(), vvh=320, reading_y=target_y, keyboard=True)
        page.set_viewport_size({'width': 600, 'height': 500})
        still(page)
        assert_contract(read_state(), vvh=500, reading_y=target_y, keyboard=False)


# ---- Scenario 9: Docked under a finger (a phone held sideways, a tablet) and with a mouse ----

def docked_room(ui, project_room, *, width, height, touch, theme='light', texts=None, addressed=False):
    """A docked window of saved rows; ``touch`` is a finger's (a coarse primary pointer), else a mouse's; ``addressed``
    rows offer Reply (room_history)."""
    page = seed_page({**ui, 'new_page': lambda **options: ui['new_page'](is_mobile=touch, **options)}, width, height,
                     touch=touch)
    page.add_init_script(VIEWPORT)
    page.add_init_script(f"localStorage.setItem('ouroboros.theme', '{theme}')")
    texts = texts or [f'Saved line {i}. ' + LONG_LINE for i in range(24)]
    page.route('**/api/chat/history**',
               lambda route: route.fulfill(json=room_history(texts, route.request.url, addressed)))
    page.goto(ui['url'])
    page.locator('#chat-messages[data-history-hydrated="true"]').wait_for()
    field, field_id = room_field(page, project_room)
    page.locator(f'#{field_id.replace("input", "messages")} [data-history-id="chat:{len(texts) - 1}"]').wait_for()
    page.evaluate('h => window.__viewport(h)', height)
    still(page)
    return page, field, field_id


DOCKED = """id => {
    const area = document.getElementById(id.replace(/input$/, 'input-area'));
    const feed = document.getElementById(id.replace(/input$/, 'messages'));
    const room = feed.closest('.project-panel') || document.getElementById('page-chat');
    const bar = room.querySelector('.chat-page-header, .project-panel-bar');
    const sidebar = document.getElementById('primary-sidebar');
    const box = el => { const r = el.getBoundingClientRect();
        return {top: r.top, bottom: r.bottom, left: r.left, right: r.right, width: r.width, height: r.height}; };
    const shown = el => el.getClientRects().length > 0 && getComputedStyle(el).visibility !== 'hidden';
    const bubble = [...feed.querySelectorAll('.chat-bubble')].filter(shown).at(-1);
    const time = bubble?.querySelector('.msg-time');
    // Each of the sidebar's controls: where its middle lies and whether a press there reaches it.
    const visible = visualViewport.height;
    const middle = el => { const r = el.getBoundingClientRect(); return [(r.left + r.right) / 2, (r.top + r.bottom) / 2]; };
    const controls = [...sidebar.querySelectorAll('button, a[href], input')].map((el, i) => {
        const hit = shown(el) && middle(el)[1] < innerHeight ? document.elementFromPoint(...middle(el)) : null;
        return [i, middle(el)[1], Boolean(hit && el.contains(hit))];
    });
    return {layout: document.documentElement.dataset.layout, pointer: document.documentElement.dataset.pointer,
        vvh: getComputedStyle(document.documentElement).getPropertyValue('--vvh').trim(),
        keyboard: document.body.classList.contains('keyboard-open'), visible, window: innerHeight, scrollY: window.scrollY,
        room: box(room), bar: box(bar), composer: box(area), sidebar: box(sidebar),
        foot: time?.textContent.trim() ? box(time) : null, controls,
        folded: 'folded' in area.querySelector('.chat-input-wrap').dataset,
        short: area.closest('[data-short-room]')?.getAttribute('data-short-room') ?? null};
}"""

# Where a real device's keyboard would stand: a plain band over the window's lower part, for the frames only.
KEYBOARD_BAND = """on => {
    document.getElementById('test-keyboard-band')?.remove();
    if (!on) return;
    const band = document.createElement('div');
    band.id = 'test-keyboard-band';
    band.style.cssText = `position:fixed;left:0;right:0;top:${visualViewport.height}px;bottom:0;z-index:2147483647;`
        + 'pointer-events:none;background:repeating-linear-gradient(45deg,#8a8f98 0 10px,#9aa0a8 10px 20px);';
    document.documentElement.appendChild(band);
}"""


def docked_frame(page, name):
    page.evaluate(KEYBOARD_BAND, True)
    shot(page, name)
    page.evaluate(KEYBOARD_BAND, False)


@pytest.mark.parametrize('theme', ['light', 'dark'])
@pytest.mark.parametrize('project_room', [False, True], ids=['main', 'project'])
@pytest.mark.parametrize('size', [(874, 402, 150), (874, 402, 292), (1180, 820, 420)],
                         ids=['sideways-150', 'sideways-292', 'tablet-420'])
def test_a_finger_s_docked_room_takes_the_visible_height_and_the_sidebar_stays_beside_it(shell_ui, size, project_room, theme):
    """DESIGN "The primary input": docked under a finger (a phone held sideways, a tablet) the content column is the room
    a soft keyboard shortens, as the phone's is: the bar keeps the column's top, the composer rests on the keyboard, the
    newest message's foot just above it, and the sidebar stays beside it, its box unchanged and live. The visual viewport is
    the emulation's (no native keyboard pans this page)."""
    width, height, visible = size
    page, field, field_id = docked_room(shell_ui, project_room, width=width, height=height, touch=True, theme=theme)
    rest_state = page.evaluate(DOCKED, field_id)
    field.fill('A draft written with the phone held sideways.')
    field.focus()
    page.evaluate('h => window.__viewport(h)', visible)
    still(page)
    typing = page.evaluate(DOCKED, field_id)
    name = f'docked-finger-{width}x{height}-{visible}-{"project" if project_room else "main"}-{theme}-{shell_ui["engine"]}'
    facts(name, {'rest': rest_state, 'typing': typing})
    docked_frame(page, name)
    assert (typing['layout'], typing['pointer']) == ('docked', 'coarse'), typing
    # The column is the room and takes the visible height; the composer rests on the keyboard, the bar at the top.
    assert round(typing['room']['height']) == visible and typing['vvh'] == f'{visible}px', typing
    assert abs(typing['composer']['bottom'] - visible) <= 1 and typing['scrollY'] == 0, typing
    assert abs(typing['bar']['top'] - typing['room']['top']) <= 1 and typing['room']['top'] == rest_state['room']['top'], typing
    # The newest message's foot rests above the composer, clear of the bar.
    foot = typing['foot']
    assert foot and foot['bottom'] <= typing['composer']['top'] + 1 and foot['top'] >= typing['bar']['bottom'] - 1, typing
    # Under the keyboard the sidebar beside it is the same box; a shorter view without one (292 px) it follows, its top in
    # place. Either way it stands on its own side of the room (either writing direction), and every control a finger
    # reached at rest whose resting middle lies in the visible part it still reaches there.
    if typing['keyboard']:
        assert typing['sidebar'] == rest_state['sidebar'], (rest_state['sidebar'], typing['sidebar'])
    else:
        assert round(typing['sidebar']['height']) == visible and typing['sidebar']['top'] == rest_state['sidebar']['top'], typing
    side, column = typing['sidebar'], typing['room']
    assert column['left'] >= side['right'] - 1 or column['right'] <= side['left'] + 1, ('beside, not over', typing)
    expected = {i for i, y, hit in rest_state['controls'] if hit and y < visible}
    assert expected and expected <= {i for i, _, hit in typing['controls'] if hit}, (rest_state['controls'], typing['controls'])
    # A keyboard-sized shrink is typed in the phone's form; 110 of 402 px is less than a keyboard's, so the room follows
    # it as a phone's does without that form.
    assert typing['keyboard'] is (visible != 292), typing
    if visible == 150:
        assert typing['short'] == '' and typing['folded'], typing
    field.blur()
    page.evaluate('h => window.__viewport(h)', height)
    still(page)
    after = page.evaluate(DOCKED, field_id)
    assert round(after['room']['height']) == height and not after['keyboard'] and after['sidebar'] == rest_state['sidebar'], after


# The field's caret line (the draft's last row, as the field scrolls it) and the part of the window the page paints (the
# body clips everything to its box: the window's height, or the visible height while the keyboard room is fixed).
CARET_LINE = """id => {
    const f = document.getElementById(id), s = getComputedStyle(f), line = parseFloat(s.lineHeight);
    f.setSelectionRange(f.value.length, f.value.length);
    const start = parseFloat(s.paddingTop), end = parseFloat(s.paddingBottom);
    const rows = Math.round((f.scrollHeight - start - end) / line);
    const r = f.getBoundingClientRect(), top = r.top + parseFloat(s.borderTopWidth) + start + line * (rows - 1) - f.scrollTop;
    const body = document.body.getBoundingClientRect(), hit = document.elementFromPoint((r.left + r.right) / 2, top + line / 2);
    return {top, bottom: top + line, painted: [Math.max(0, body.top), Math.min(innerHeight, body.bottom)],
        visible: visualViewport.height, hit: Boolean(hit && (hit === f || f.contains(hit))),
        vvh: getComputedStyle(document.documentElement).getPropertyValue('--vvh').trim(),
        keyboard: document.body.classList.contains('keyboard-open'),
        room: (f.closest('.project-panel') || document.getElementById('page-chat')).getBoundingClientRect().height};
}"""


@pytest.mark.parametrize('project_room', [False, True], ids=['main', 'project'])
@pytest.mark.parametrize('visible', [16, 150])
def test_a_finger_s_docked_room_too_short_for_its_bar_and_a_line_leaves_the_caret_to_the_browser(shell_ui, visible, project_room):
    """Safari with several tabs leaves 16 px over a sideways phone's keyboard (review A1): the 64 px bar alone is taller,
    so a room there would put the draft's caret line outside the page. Where the visible height cannot hold the room's
    bar and one line of its field, the docked page does not follow the keyboard: it stays as tall as the window with the
    caret line laid out whole in it, and the browser pans its visual viewport to that line (headless engines do not
    pan; the line is read where the page paints it). 150 px holds them: the keyboard room, the caret line in view."""
    page, field, field_id = docked_room(shell_ui, project_room, width=874, height=402, touch=True)
    field.fill('A line above\nAnother saved line\nThe current caret line')
    field.focus()
    page.evaluate('h => window.__viewport(h)', visible)
    still(page)
    caret = page.evaluate(CARET_LINE, field_id)
    facts(f'docked-caret-874x402-{visible}-{"project" if project_room else "main"}-{shell_ui["engine"]}', caret)
    painted_top, painted_bottom = caret['painted']
    assert caret['hit'] and painted_top - 0.5 <= caret['top'] and caret['bottom'] <= painted_bottom + 0.5, caret
    if visible == 16:
        assert (caret['vvh'], caret['keyboard'], round(caret['room'])) == ('100dvh', False, 402), caret
    else:
        assert (caret['vvh'], caret['keyboard']) == ('150px', True) and caret['bottom'] <= visible + 0.5, caret


def test_a_finger_s_docked_room_takes_over_only_where_the_typed_line_fits_whole(shell_ui):
    """The switch between the browser's pan and the docked keyboard room (review D3): swept up from 16 px and back down,
    each visible height shows the draft's caret line whole: below the switch the page stays the window's and the line
    is painted whole in it; above it the keyboard room holds the line between its bar and the keyboard. Where the room
    takes over counts what lies between the bar's bottom and the field's first line (the composer's air, the text row's
    and the field's padding), so 98 px, which cut the line's last 1.6 px, is the browser's."""
    page, field, field_id = docked_room(shell_ui, False, width=874, height=402, touch=True)
    field.fill('A line above\nAnother saved line\nThe current caret line')
    field.focus()
    rows = []
    for visible in (16, 96, 97, 98, 100, 101, 102, 108, 114, 120, 124, 126, 150, 126, 120, 114, 108, 102, 101, 100, 98, 97, 96, 16):
        page.evaluate('h => window.__viewport(h)', visible)
        still(page)
        caret = page.evaluate(CARET_LINE, field_id)
        caret['bar'] = page.evaluate("() => document.querySelector('#page-chat .chat-page-header').getBoundingClientRect().bottom")
        rows.append(caret)
    facts(f'docked-switch-sweep-{shell_ui["engine"]}', {'rows': rows})
    for row in rows:
        if row['keyboard']:
            assert row['hit'] and row['bar'] - 0.5 <= row['top'] and row['bottom'] <= row['visible'] + 0.5, row
        else:
            painted_top, painted_bottom = row['painted']
            assert row['vvh'] == '100dvh' and row['hit'] and painted_top - 0.5 <= row['top'] and row['bottom'] <= painted_bottom + 0.5, row
    assert {row['keyboard'] for row in rows} == {True, False}, 'the sweep crosses the switch'


@pytest.mark.parametrize('project_room', [False, True], ids=['main', 'project'])
def test_a_hardware_keyboard_tablet_s_shorter_window_is_no_keyboard(shell_ui, project_room):
    """A tablet with a hardware keyboard (review A3): its window made shorter as a whole, 1180x820 to 1180x420, with the
    field focused and the engine's own visual viewport following the window (no emulation). Docked under a finger a
    keyboard is a visual viewport shorter than the layout one; a window that shrinks as a whole is none: the room takes
    the window's height without the keyboard room. A visual viewport alone at 420 px opens it (the docked guard above)."""
    page = seed_page({**shell_ui, 'new_page': lambda **options: shell_ui['new_page'](is_mobile=True, **options)}, 1180, 820,
                     touch=True)
    texts = [f'Saved line {i}. ' + LONG_LINE for i in range(24)]
    page.route('**/api/chat/history**', lambda route: route.fulfill(json=history(texts)))
    page.goto(shell_ui['url'])
    page.locator('#chat-messages[data-history-hydrated="true"]').wait_for()
    field, field_id = room_field(page, project_room)
    field.fill('A draft typed on a hardware keyboard.')
    field.focus()
    still(page)
    page.set_viewport_size({'width': 1180, 'height': 420})
    still(page)
    state = page.evaluate(DOCKED, field_id)
    facts(f'docked-hardware-1180x420-{"project" if project_room else "main"}-{shell_ui["engine"]}', state)
    assert (state['layout'], state['pointer'], state['window'], state['visible']) == ('docked', 'coarse', 420, 420), state
    assert not state['keyboard'] and state['vvh'] == '420px' and round(state['room']['height']) == 420, state


MENU_BESIDE_PLUS = """id => {
    const area = document.getElementById(id.replace(/input$/, 'input-area')), wrap = area.querySelector('.chat-input-wrap');
    const menu = area.querySelector('.composer-menu'), plus = area.querySelector('.chat-plus-btn');
    const m = menu.getBoundingClientRect(), p = plus.getBoundingClientRect();
    const hit = document.elementFromPoint((m.left + m.right) / 2, (m.top + m.bottom) / 2);
    return {layout: document.documentElement.dataset.layout, folded: 'folded' in wrap.dataset,
        dy: wrap.style.getPropertyValue('--fold-menu-dy'), off: Math.abs((m.top + m.bottom - p.top - p.bottom) / 2),
        top: m.top, bottom: m.bottom, visible: visualViewport.height, reached: Boolean(hit && menu.contains(hit))};
}"""


@pytest.mark.parametrize('project_room', [False, True], ids=['main', 'project'])
def test_a_short_docked_room_turned_upright_folds_with_its_menu_beside_plus(shell_ui, project_room):
    """A short docked room under a finger folds its capsule row with no ☰ drawn (review N1). Turned upright at once, within
    the fold's settle, the phone's short room folds again: ☰ lies beside "+" on the field's line above the keyboard and
    takes its press, measured in the new layout, not carried over from the docked one where it had no box."""
    page, field, field_id = docked_room(shell_ui, project_room, width=874, height=402, touch=True)
    field.fill('A draft written sideways.')
    field.focus()
    page.evaluate('window.__viewport(150)')
    page.wait_for_function("document.body.classList.contains('keyboard-open')")
    still(page)
    sideways = page.evaluate(MENU_BESIDE_PLUS, field_id)
    page.set_viewport_size({'width': 402, 'height': 874})
    page.evaluate("() => { window.dispatchEvent(new Event('orientationchange')); window.__viewport(150); }")
    page.wait_for_function("document.documentElement.dataset.layout === 'stack'")
    still(page)
    turned = page.evaluate(MENU_BESIDE_PLUS, field_id)
    facts(f'docked-turned-menu-{"project" if project_room else "main"}-{shell_ui["engine"]}', {'sideways': sideways, 'turned': turned})
    assert sideways['layout'] == 'docked' and sideways['folded'] and sideways['dy'] == '', sideways
    assert turned['layout'] == 'stack' and turned['folded'], turned
    assert turned['off'] <= 1 and turned['top'] >= 0 and turned['bottom'] <= turned['visible'] + 0.5 and turned['reached'], turned


# One control that floats above a typing composer, ↓ as reading back shows it, Back to reading as a navigation shows it or
# a dictation's offer as voice_controls.js shows it (each on its own: the others are not shown): its box, whether it is
# drawn, whole (a press inset at each of its sides meets it or what lies over it: nothing clips it there), over the part
# of the staged files' strip their scroller shows, and what a press at its centre meets (for the offer, its Insert too);
# and what a press at the bar's Panic meets.
FLOATS = """({id, control}) => {
    const area = document.getElementById(id.replace(/input$/, 'input-area')), wrap = area.querySelector('.chat-input-wrap');
    const down = area.querySelector('.chat-scroll-bottom-btn'), back = wrap.querySelector('.rw-back');
    const strip = area.querySelector('.chat-attachment-preview'), room = area.closest('.project-panel') || document.getElementById('page-chat');
    const bar = room.querySelector('.chat-page-header, .project-panel-bar'), panic = bar.querySelector('[data-chat-command="panic"]');
    const box = el => el.getBoundingClientRect(), height = visualViewport.height;
    const top = (x, y) => (y >= 0 && y < height ? document.elementFromPoint(x, y) : null);
    const answers = (el, x, y) => y >= 0 && y < height && document.elementsFromPoint(x, y).some(n => el.contains(n));
    let s = box(strip), files = {top: s.top, bottom: s.bottom, left: s.left, right: s.right};
    for (let a = strip.parentElement; a && a !== document.documentElement; a = a.parentElement) {
        const st = getComputedStyle(a);
        if (st.overflowX === 'visible' && st.overflowY === 'visible') continue;
        const v = box(a);
        files = {top: Math.max(files.top, v.top), bottom: Math.min(files.bottom, v.bottom), left: Math.max(files.left, v.left),
            right: Math.min(files.right, v.right)};
    }
    const sight = el => {
        const r = box(el), st = getComputedStyle(el), x = (r.left + r.right) / 2, y = (r.top + r.bottom) / 2, hit = top(x, y);
        return {top: r.top, bottom: r.bottom, left: r.left, right: r.right,
            drawn: r.width > 0 && r.height > 0 && st.visibility !== 'hidden' && parseFloat(st.opacity) > 0,
            whole: [[x, r.top + 2], [x, r.bottom - 2], [r.left + 2, y], [r.right - 2, y]].every(([px, py]) => answers(el, px, py)),
            overFiles: Math.min(r.right, files.right) > Math.max(r.left, files.left) + 0.5
                && Math.min(r.bottom, files.bottom) > Math.max(r.top, files.top) + 0.5,
            reached: Boolean(hit && el.contains(hit)), hitBy: hit ? (hit.getAttribute('aria-label') || hit.title || hit.className) : null};
    };
    // ↓ at the end of its own fade (style.css), shown or put back: the room's own reads since the test showed it
    // (a re-read of the composer's reserve once the keyboard goes down) hide it again at the feed's newest row, and a
    // fade just begun reads as not drawn.
    const showDown = on => {
        down.classList.toggle('visible', on);
        for (const a of down.getAnimations()) if (a.effect?.getComputedTiming?.().iterations !== Infinity) a.finish();
    };
    const hidden = back.hidden, visible = down.classList.contains('visible');
    back.hidden = control !== 'back';
    showDown(control === 'down');
    // A dictation's offer as voice_controls.js shows it: a group in the wrap, its note and words in one body, Insert, Copy and ×.
    let offer = wrap.querySelector(':scope > .voice-offer'), made = false;
    if (control === 'voice' && !offer) {
        made = true;
        offer = document.createElement('div');
        offer.className = 'voice-offer';
        offer.setAttribute('role', 'group');
        offer.innerHTML = '<div class="scroll-fade-focus-frame"><div class="voice-offer-text scroll-fade-y"><p class="voice-offer-note">'
            + 'The draft changed while this was transcribed.</p><p class="voice-offer-words">Dictated words waiting for the owner.</p></div>'
            + '</div><div class="voice-offer-actions">'
            + '<button class="btn btn-sm btn-primary" type="button">Insert</button><button class="btn btn-sm btn-default" type="button">Copy</button>'
            + '<button class="voice-offer-close" type="button" aria-label="Discard dictated text">×</button></div>';
        wrap.append(offer);
        area.dispatchEvent(new Event('ouro:composer-reserve'));  // as voice_controls.js has the room read it
    }
    const p = box(panic), atPanic = top((p.left + p.right) / 2, (p.top + p.bottom) / 2);
    const out = {kind: area.closest('[data-short-room]')?.getAttribute('data-short-room') ?? null,
        layout: document.documentElement.dataset.layout, dir: getComputedStyle(area).direction,
        keyboard: document.body.classList.contains('keyboard-open'), barBottom: box(bar).bottom, areaTop: box(area).top,
        place: sight(control === 'down' ? down : control === 'back' ? back : offer),
        insert: control === 'voice' ? sight(offer.querySelector('.btn-primary')) : null,
        panic: Boolean(atPanic && panic.contains(atPanic))};
    if (made) offer.remove();
    back.hidden = hidden;
    showDown(visible);
    return out;
}"""


# (layout, width, height, visible px, a staged reply too ('cancelled': staged, then cancelled with Esc while typing),
# direction, whether ↓ and Back to reading have a clear band)
FLOAT_CASES = [(layout, width, height, visible, reply, direction, band)
               for layout, width, height, visible, band, replies in [
                   ('docked', 874, 402, 150, False, (False, True)), ('stack', 667, 375, 180, False, (False, True)),
                   ('docked', 1180, 820, 295, True, (True,)), ('docked', 1180, 820, 240, True, (False, 'cancelled')),
                   ('stack', 390, 844, 508, True, (False, True))]
               for reply in replies for direction in ('ltr', 'rtl')]
REPLY_IDS = {False: '', True: '-reply', 'cancelled': '-reply-cancelled'}


@pytest.mark.parametrize('case', FLOAT_CASES, ids=[f'{c[0]}-{c[1]}x{c[3]}{REPLY_IDS[c[4]]}-{c[5]}' for c in FLOAT_CASES])
def test_what_floats_above_a_typing_composer_shows_only_where_the_band_under_the_bar_holds_it(shell_ui, case):
    """↓, Back to reading and a dictation's offer float above a typing composer that holds staged files (and a staged
    reply), in either layout (review D1; the offer, round 3). Where the band between the bar's bottom and the composer cannot
    hold ↓ (a sideways phone at 150 px, docked; a phone held sideways at 180 px, stacked: the composer reaches the bar)
    they would stand in the bar's band, where a press meets Panic: there none is drawn, and Panic is the top at its own
    centre. Where the room has the band (a tablet at 295 px, a phone at 508 px) ↓ and Back to reading stand above the
    composer, whole, clear of the files and the bar, and take their press, and the offer is shown below the bar (kept to
    the band where its sheet would reach under it, #4683) with its Insert taking its press; once the keyboard goes down,
    they are shown again, whole below the bar and taking their press, and Panic its own (#4683: the resting composer
    reached the bar). A tablet at 240 px whose composer cannot hold its four files with a line and the feed's 60 px
    is short for them, a reply or not, also once a staged reply is cancelled with Esc while typing (#4683): the band
    holds all three there too. Left to right and right to left."""
    layout, width, height, visible, reply, direction, band = case
    if layout == 'docked':
        page, field, field_id = docked_room(shell_ui, False, width=width, height=height, touch=True, texts=[LONG_LINE] * 12,
                                            addressed=reply)
    else:
        page, field, field_id = loaded_browser_room(shell_ui, False, [LONG_LINE] * 12, width=width, height=height,
                                                    addressed=reply)
    page.evaluate("d => { document.documentElement.dir = d; }", direction)  # what i18n.js does for a right-to-left language
    area = page.locator('#' + field_id.replace('input', 'input-area'))
    if reply:
        stage_reply(page, field_id)
    area.locator('input[type=file]').set_input_files(
        [{'name': STAGED_NAME.format(n), 'mimeType': 'text/plain', 'buffer': b'text'} for n in range(1, 5)])
    field.fill('A draft\nwith a second line\nand a third')
    field.focus()
    page.evaluate('h => window.__viewport(h)', visible)
    page.wait_for_function("document.body.classList.contains('keyboard-open')")
    still(page)
    if reply == 'cancelled':  # Esc in the draft drops the reply; the files stay
        page.keyboard.press('Escape')
        still(page)
        assert page.evaluate(STAGED, field_id)['cancel'] is None, 'the reply is gone'
    area.locator('.chat-scroll-bottom-btn').evaluate("b => b.classList.add('visible')")  # as reading back shows it
    still(page)  # ↓'s own fade in
    name = f'floats-{layout}-{width}x{visible}{REPLY_IDS[reply]}-{direction}-{shell_ui["engine"]}'
    floats = {control: page.evaluate(FLOATS, {'id': field_id, 'control': control}) for control in ('down', 'back', 'voice')}
    facts(name, floats)
    docked_frame(page, name)
    if visible == 240:  # short for its files alone, the reply cancelled or never staged (#4683)
        assert all(seen['kind'] == 'staged' for seen in floats.values()), floats
    for control, seen in floats.items():
        place = seen['place']
        assert seen['layout'] == layout and seen['keyboard'] and seen['panic'], (control, seen)
        if not band:
            assert not place['drawn'] and not place['reached'], (control, seen)
        elif control == 'voice':  # shown where ↓ is, below the bar, its Insert taking its press
            assert place['drawn'] and seen['insert']['drawn'] and seen['insert']['reached'], (control, seen)
            assert place['top'] >= seen['barBottom'] - 0.5, (control, seen)
        else:
            assert place['drawn'] and place['whole'] and not place['overFiles'], (control, seen)
            assert place['top'] >= seen['barBottom'] - 0.5 and place['reached'], (control, seen)
    if not band:  # the keyboard down: no short room; the composer leaves ↓'s band under the bar, so all three are drawn
        field.blur()
        page.evaluate('h => window.__viewport(h)', height)
        still(page)
        area.locator('.chat-scroll-bottom-btn').evaluate("b => b.classList.add('visible')")  # as reading back shows it
        still(page)
        rested = {control: page.evaluate(FLOATS, {'id': field_id, 'control': control})
                  for control in ('down', 'back', 'voice')}
        facts(f'{name}-keyboard-down', rested)
        for control, seen in rested.items():
            place = seen['place']
            assert not seen['keyboard'] and seen['kind'] is None and seen['panic'], (control, seen)
            assert place['drawn'] and place['whole'] and place['reached'], (control, seen)
            assert place['top'] >= seen['barBottom'] - 0.5, ('below the bar', control, seen)
            assert control != 'voice' or (seen['insert']['drawn'] and seen['insert']['reached']), (control, seen)


# ↓ and Back to reading shown together (a navigation left a passage and the feed is off its newest row): each one's box
# and what a press at its centre meets.
BOTH = """id => {
    const area = document.getElementById(id.replace(/input$/, 'input-area')), wrap = area.querySelector('.chat-input-wrap');
    const down = area.querySelector('.chat-scroll-bottom-btn'), back = wrap.querySelector('.rw-back');
    const hidden = back.hidden, visible = down.classList.contains('visible');
    back.hidden = false;
    down.classList.add('visible');
    const press = el => { const r = el.getBoundingClientRect(), hit = document.elementFromPoint((r.left + r.right) / 2, (r.top + r.bottom) / 2);
        return {left: r.left, right: r.right, top: r.top, bottom: r.bottom, own: Boolean(hit && el.contains(hit)),
            hitBy: hit ? (hit.getAttribute('aria-label') || hit.className) : null}; };
    const out = {dir: getComputedStyle(area).direction, kind: area.closest('[data-short-room]')?.getAttribute('data-short-room') ?? null,
        down: press(down), back: press(back)};
    back.hidden = hidden;
    down.classList.toggle('visible', visible);
    return out;
}"""


@pytest.mark.parametrize('direction', ['ltr', 'rtl'])
@pytest.mark.parametrize('case', [('docked', 1180, 820, 295, True), ('stack', 390, 844, 508, False)],
                         ids=['docked-1180x295-reply', 'stack-390x508'])
def test_back_to_reading_and_scroll_down_shown_together_each_take_their_own_press(shell_ui, case, direction):
    """Back to reading stands at the composer's start and ↓ at its end, in either writing direction (round 3): shown
    together, neither lies over the other and each takes its own press, in a short room (a tablet at 295 px with a reply
    and files) and a roomy one (a phone at 508 px). Right to left, Back to reading stood at the physical left, over ↓."""
    layout, width, height, visible, reply = case
    if layout == 'docked':
        page, field, field_id = docked_room(shell_ui, False, width=width, height=height, touch=True, texts=[LONG_LINE] * 12,
                                            addressed=reply)
    else:
        page, field, field_id = loaded_browser_room(shell_ui, False, [LONG_LINE] * 12, width=width, height=height,
                                                    addressed=reply)
    page.evaluate("d => { document.documentElement.dir = d; }", direction)  # what i18n.js does for a right-to-left language
    area = page.locator('#' + field_id.replace('input', 'input-area'))
    if reply:
        stage_reply(page, field_id)
    area.locator('input[type=file]').set_input_files(
        [{'name': STAGED_NAME.format(n), 'mimeType': 'text/plain', 'buffer': b'text'} for n in range(1, 5)])
    field.fill('A draft\nwith a second line\nand a third')
    field.focus()
    page.evaluate('h => window.__viewport(h)', visible)
    page.wait_for_function("document.body.classList.contains('keyboard-open')")
    still(page)
    both = page.evaluate(BOTH, field_id)
    facts(f'both-{layout}-{width}x{visible}-{direction}-{shell_ui["engine"]}', both)
    assert both['dir'] == direction and both['down']['own'] and both['back']['own'], both
    assert both['down']['right'] <= both['back']['left'] + 0.5 or both['back']['right'] <= both['down']['left'] + 0.5, both


DICTATED = 'Dictated words waiting for the owner.'
# A dictation's offer delivered through the production voice component (voice_controls.js bindVoiceControls), as review
# Astra's flow delivers it: a stand-in engine whose transcription lands after the draft changed, so the component shows
# its own offer above the composer (Insert, Copy, Discard); the composer's insertAtCursor stands in for composer.js's
# (the words at the caret). Each call delivers one offer, replacing a waiting one.
OFFER = """async ({id, text}) => {
    if (!window.__offer) {
        const {bindVoiceControls} = await import('./modules/voice_controls.js');
        const input = document.getElementById(id), slot = document.createElement('span');
        slot.hidden = true;  // the stand-in's mic slot: no engine runs here, so it shows nothing
        input.closest('.chat-input-wrap').append(slot);
        let deliver = null;
        bindVoiceControls({composer: {input, voiceSlot: slot, insertAtCursor: words => {
                input.setRangeText(words, input.selectionStart, input.selectionEnd, 'end');
                input.dispatchEvent(new Event('input', {bubbles: true}));
            }},
            speech: {selected: () => ({available: false}), onChange: () => () => {}},
            makeDictation: options => { deliver = options.onTranscript; return {destroy() {}}; }});
        window.__offer = words => deliver({kind: 'offer', text: words});
    }
    window.__offer(text);
}"""
# With or without an offer waiting: its box and each of its actions with what a press at its centre meets; Back to
# reading and ↓, whether drawn, whether their centre lies under the offer and what a press there meets.
OFFER_PRESS = """id => {
    const area = document.getElementById(id.replace(/input$/, 'input-area')), wrap = area.querySelector('.chat-input-wrap');
    const offer = wrap.querySelector('.voice-offer'), back = wrap.querySelector('.rw-back');
    const down = area.querySelector('.chat-scroll-bottom-btn'), o = offer?.getBoundingClientRect();
    const at = el => { const r = el.getBoundingClientRect(), x = (r.left + r.right) / 2, y = (r.top + r.bottom) / 2;
        const hit = document.elementFromPoint(x, y);
        return {left: r.left, right: r.right, top: r.top, bottom: r.bottom, own: Boolean(hit && el.contains(hit)),
            inOffer: Boolean(hit && offer?.contains(hit)), under: Boolean(o) && x > o.left && x < o.right && y > o.top && y < o.bottom,
            hitBy: hit ? (hit.closest('button')?.getAttribute('aria-label') || hit.className) : null}; };
    const drawn = el => el.getClientRects().length > 0 && getComputedStyle(el).visibility !== 'hidden'
        && getComputedStyle(el).pointerEvents !== 'none';
    return {dir: getComputedStyle(area).direction, kind: area.closest('[data-short-room]')?.getAttribute('data-short-room') ?? null,
        offer: o ? {left: o.left, right: o.right, top: o.top, bottom: o.bottom} : null,
        actions: offer ? [...offer.querySelectorAll('.voice-offer-actions button')].map(at) : [],
        back: {...at(back), drawn: drawn(back)}, down: {...at(down), drawn: drawn(down)}};
}"""
# A dictation long enough to wrap and, in a short room's one-row offer, to scroll inside it.
LONG_DICTATED = ' '.join(f'{DICTATED[:-1]}, part {n}.' for n in range(1, 5))
# Group printed text fragments by visual line: a bidi line can have several rectangles, and wrapping spaces have no ink.
# Check the entire line's geometry and press at 10 % and 50 % of every printed fragment.
OFFER_LINES = r"""id => {
    const area = document.getElementById(id.replace(/input$/, 'input-area')), offer = area.querySelector('.voice-offer');
    const body = offer.querySelector('.voice-offer-text'), words = offer.querySelector('.voice-offer-words');
    const room = area.closest('.project-panel') || document.getElementById('page-chat');
    const range = document.createRange(), seen = body.getBoundingClientRect();
    // WebKit may omit a left scrollbar from clientLeft. Measure the unpadded inline span independently of the words.
    const ruler = document.createElement('div');
    ruler.style.height = '0px';
    body.append(ruler);
    const {left, right} = ruler.getBoundingClientRect();
    ruler.remove();
    const text = words.firstChild;
    const lines = new Map();
    for (const token of text.data.matchAll(/\S+/gu)) {
        range.setStart(text, token.index);
        range.setEnd(text, token.index + token[0].length);
        for (const r of range.getClientRects()) {
            if (r.width <= 0 || r.height <= 0) continue;
            let line = lines.get(r.top);
            if (!line) {
                line = {top: r.top, inBody: true, points: []};
                lines.set(r.top, line);
            }
            line.inBody &&= r.top >= seen.top - 0.5 && r.bottom <= seen.bottom + 0.5
                && r.left >= left - 0.5 && r.right <= right + 0.5;
            line.points.push(...[0.1, 0.5].map(f => {
                const hit = document.elementFromPoint(r.left + r.width * f, (r.top + r.bottom) / 2);
                return hit && words.contains(hit) ? 'words' : hit ? (hit.closest('button')?.getAttribute('aria-label') || hit.className) : null;
            }));
        }
    }
    const periodOnRight = el => {
        const node = el.firstChild, n = node.length;
        range.setStart(node, n - 2); range.setEnd(node, n - 1);
        const before = range.getBoundingClientRect().left;
        range.setStart(node, n - 1); range.setEnd(node, n);
        return node.data.endsWith('.') && range.getBoundingClientRect().left > before;
    };
    return {barBottom: room.querySelector('.chat-page-header, .project-panel-bar').getBoundingClientRect().bottom,
        offerTop: offer.getBoundingClientRect().top, scrolls: body.scrollHeight > body.clientHeight + 1, top: body.scrollTop,
        noteEndsLTR: periodOnRight(offer.querySelector('.voice-offer-note')),
        wordsEndLTR: periodOnRight(words),
        accessible: body.tabIndex === 0 && body.getAttribute('role') === 'region'
            && Boolean(body.getAttribute('aria-label')) && words.getAttribute('aria-live') === 'polite',
        lines: [...lines.values()].sort((a, b) => a.top - b.top)};
}"""
# The notice standing in the page (its words even while held), whether its stack holds it (toast.js `hold`: hidden, its
# time stopped) and whether it is shown: its stack visible and a press at its middle meeting it.
NOTICE = """() => {
    const n = document.querySelector('.toast:not(.is-hiding)'), s = n?.closest('#toast-stack, .toast-stack');
    const r = n?.getBoundingClientRect();
    const hit = r && document.elementFromPoint((r.left + r.right) / 2, (r.top + r.bottom) / 2);
    return {text: n ? n.textContent.trim() : null, held: Boolean(s?.hasAttribute('data-held')),
        height: visualViewport.height,
        shown: Boolean(n && s && !s.hasAttribute('data-held') && getComputedStyle(s).visibility === 'visible'
            && r.width > 0 && r.height > 0 && hit && n.contains(hit))};
}"""
# A visible height that leaves the docked tablet's typing room a place for a notice above its composer (toast.js
# placeStack): the room no longer short (measured at 550 px of 820, right to left).
ROOMY_VISIBLE = 550


def work_row_room(ui, *, width, height, visible, staged, direction):
    """Main at a work's passage through a finger's press on its row in the work list (Back to reading shown), then a
    draft typed with the keyboard up at ``visible`` px; ``staged``: a reply and four files as well (review Astra's flow),
    or ``'reply'``: the reply alone."""
    from tests import test_room_work_browser as rw
    page = ui['new_page'](viewport={'width': width, 'height': height}, has_touch=True, is_mobile=True)
    page.add_init_script(VIEWPORT)
    history = [*rw.reading(12), rw.progress('rw-live', 'Comparing the cited pages.', 20), *rw.reading(5, 30)]
    for index, row in enumerate(history):
        row['row_address'] = f"row:1@{row['ts']}#{index:012x}"  # a saved row's address: its Reply needs it
    transport = rw.Transport(page, history={1: history}, activities=[rw.activity('rw-live')])
    rw.open_app({**ui, 'page': page}, transport, theme='light')
    page.wait_for_selector('#chat-messages .chat-bubble')
    page.evaluate('h => window.__viewport(h)', height)
    rw.wait_facts(page, 'main', lambda f: not f['disabled'], 'the work list ready')
    page.locator('#chat-messages').evaluate('f => { f.scrollTop = f.scrollHeight * 0.4; }')
    still(page)
    rw.trigger(page).tap()
    rw.row_main(page, 'rw-live').tap()
    rw.wait_facts(page, 'main', lambda f: f['surfaceHidden'] and f['back'], 'Back to reading after a press on the row')
    page.evaluate("d => { document.documentElement.dir = d; }", direction)  # what i18n.js does for a right-to-left language
    field = page.locator('#chat-input')
    if staged:
        stage_reply(page, 'chat-input')
    if staged is True:
        page.locator('#chat-input-area input[type=file]').set_input_files(
            [{'name': STAGED_NAME.format(n), 'mimeType': 'text/plain', 'buffer': b'text'} for n in range(1, 5)])
    field.fill('A draft\nwith a second line\nand a third')
    field.focus()
    page.evaluate('h => window.__viewport(h)', visible)
    page.wait_for_function("document.body.classList.contains('keyboard-open')")
    still(page)
    return page, field


def offer_press(page, field, label):
    """A new offer, then a finger's tap at the centre of its ``label`` action: what the click reached (trusted or not),
    the draft after it, whether an offer still waits and what the page copied."""
    field.focus()
    page.wait_for_function("document.body.classList.contains('keyboard-open')")
    page.evaluate(OFFER, {'id': 'chat-input', 'text': DICTATED})
    still(page)
    box = page.locator(f'#chat-input-area .voice-offer button[aria-label="{label}"]').bounding_box()
    page.evaluate("""() => { window.__press = null; window.addEventListener('click', e => { window.__press = {
        trusted: e.isTrusted, label: e.target.closest('button')?.getAttribute('aria-label') ?? String(e.target.className)}; },
        {once: true, capture: true}); }""")
    page.touchscreen.tap(box['x'] + box['width'] / 2, box['y'] + box['height'] / 2)
    page.wait_for_function('window.__press')
    still(page)
    return page.evaluate("""() => ({...window.__press, draft: document.getElementById('chat-input').value,
        waiting: Boolean(document.querySelector('#chat-input-area .voice-offer')), copied: window.__copied || []})""")


@pytest.mark.parametrize('direction', ['ltr', 'rtl'])
@pytest.mark.parametrize('case', [(1180, 820, 295, True), (390, 844, 508, False)],
                         ids=['docked-1180x295-reply-files', 'stack-390x508'])
def test_a_waiting_dictation_offer_takes_its_own_presses_beside_back_to_reading(shell_ui, case, direction):
    """A dictation's offer waits above the composer while Back to reading is shown (a press on a work row left a
    passage), on a tablet typing at 295 px with a reply and files and on a phone at 508 px, either writing direction
    (round 4, Refs #4677). The offer stands at the composer's end and, while its choice waits, above Back to reading and
    ↓ where they meet: a finger's tap on Insert, Copy and Discard each reaches that action (Insert puts the words in the
    draft, Copy copies them, Discard leaves the draft), Back to reading and ↓ take their own press where the offer does
    not lie over them, and both take it again once the offer has closed. Before, Back to reading lay over Insert and Copy
    right to left on the tablet and in either direction on the phone, and ↓ over Discard left to right on both. The
    tablet's short room keeps the offer to the band under the bar, one row whose note and words scroll beside its actions
    (#4683: its words lay under the bar there, a press on them meeting the bar's controls), and typing on in the draft
    leaves the words where their reader scrolled them (#4683: each typed letter laid the offer out again, back at its
    first line)."""
    width, height, visible, staged = case
    page, field = work_row_room(shell_ui, width=width, height=height, visible=visible, staged=staged, direction=direction)
    page.evaluate(OFFER, {'id': 'chat-input', 'text': DICTATED})
    still(page)
    name = f'offer-{width}x{visible}-{direction}-{shell_ui["engine"]}'
    waiting = page.evaluate(OFFER_PRESS, 'chat-input')
    facts(name, waiting)
    assert waiting['dir'] == direction and waiting['offer'] and waiting['back']['drawn'], waiting
    if width >= 720:  # the docked tablet's composer holds both apart: the offer at its end, Back to reading at its start
        offer, back = waiting['offer'], waiting['back']
        apart = offer['right'] <= back['left'] + 0.5 if direction == 'rtl' else back['right'] <= offer['left'] + 0.5
        assert apart, ('the offer stands at the composer end, clear of Back to reading', waiting)
    # A longer dictation: the offer stays below the bar and its words with it, line by line, a press at 10 % and 50 % of
    # a line's width meeting the words: its first line as it opens and its last with its body scrolled to the end.
    page.evaluate(OFFER, {'id': 'chat-input', 'text': LONG_DICTATED})
    still(page)
    first = page.evaluate(OFFER_LINES, 'chat-input')
    page.locator('#chat-input-area .voice-offer-text').evaluate('b => { b.scrollTop = b.scrollHeight; }')
    still(page)
    last = page.evaluate(OFFER_LINES, 'chat-input')
    page.keyboard.type('X')  # the owner types on in the draft, which kept its focus, while the offer waits
    still(page)
    typed = page.evaluate(OFFER_LINES, 'chat-input')
    facts(f'{name}-lines', {'first': first, 'last': last, 'typed': typed})
    assert len(first['lines']) > 1 and (first['scrolls'] or not staged), ('the short room\'s offer scrolls its words', first)
    for seen, line in ((first, first['lines'][0]), (last, last['lines'][-1]), (typed, typed['lines'][-1])):
        assert seen['offerTop'] >= seen['barBottom'] - 0.5, ('the offer below the bar', seen)
        assert line['inBody'] and line['top'] >= seen['barBottom'] - 0.5 and all(p == 'words' for p in line['points']), seen
    assert 'X' in field.input_value() and abs(typed['top'] - last['top']) <= 1, ('typing keeps its place', last, typed)
    draft = field.input_value()
    for label in ('Insert', 'Discard dictated text', 'Copy'):  # Copy last: its "Copied." notice stands over the room
        press = offer_press(page, field, label)
        facts(f'{name}-{label.split()[0].lower()}', press)
        assert press['trusted'] and press['label'] == label and not press['waiting'], (label, press)
        if label == 'Insert':
            assert DICTATED in press['draft'] and press['draft'] != draft, press
            draft = press['draft']
        else:
            assert press['draft'] == draft, (label, press)
        if label == 'Copy':
            assert press['copied'][-1:] == [DICTATED], press
    for control in ('back', 'down'):  # while the offer waited
        seen = waiting[control]
        assert not seen['drawn'] or (seen['inOffer'] if seen['under'] else seen['own']), (control, waiting)

    def closed(label):  # the offer gone, Back to reading and ↓ take their own press again at the room's own size
        seen = page.evaluate(OFFER_PRESS, 'chat-input')
        facts(f'{name}-{label}', seen)
        assert seen['offer'] is None and seen['back']['drawn'] and seen['back']['own'], (label, seen)
        assert not seen['down']['drawn'] or seen['down']['own'], (label, seen)

    # Copy's notice is shown where the room leaves it a place, else held unseen with its time stopped (toast.js
    # placeStack), as in the tablet's short room with its files: Back to reading and ↓ take their press beside it there,
    # and once the room grows it is read and goes by its own time. Then, at this size again, the room as before.
    notice = page.evaluate(NOTICE)
    facts(f'{name}-notice', notice)
    assert 'Copied' in (notice['text'] or '') and (notice['held'] or notice['shown']), ('the Copy notice', notice)
    if notice['held']:
        closed('closed-held')
        page.evaluate('h => window.__viewport(h)', ROOMY_VISIBLE)
        page.wait_for_function(f'() => ({NOTICE})().shown')  # read where there is room
        facts(f'{name}-notice-shown', page.evaluate(NOTICE))
    page.wait_for_function("() => !document.querySelector('.toast')")  # the notice's own time (toast.js, 6 s)
    if notice['held']:
        page.evaluate('h => window.__viewport(h)', visible)
        page.wait_for_function("document.body.classList.contains('keyboard-open')")
    still(page)
    closed('closed')


# What floats above the composer as the room shows it, ↓, Back to reading and a waiting dictation's offer with its Insert:
# each one's box, whether it is laid out and drawn, and whether a press at its centre meets it (or the offer, which
# stands above ↓ and Back to reading where they meet); the bar's bottom, what the composer holds and whether a press at
# the centre of the bar's Panic (measured only, never pressed) meets Panic.
BAR_BAND = """id => {
    const area = document.getElementById(id.replace(/input$/, 'input-area')), wrap = area.querySelector('.chat-input-wrap');
    const room = area.closest('.project-panel') || document.getElementById('page-chat');
    const bar = room.querySelector('.chat-page-header, .project-panel-bar'), offer = wrap.querySelector('.voice-offer');
    const meets = el => { if (!el) return null; const r = el.getBoundingClientRect(), st = getComputedStyle(el);
        const y = (r.top + r.bottom) / 2, hit = y >= 0 && y < visualViewport.height ? document.elementFromPoint((r.left + r.right) / 2, y) : null;
        return {top: r.top, bottom: r.bottom, laid: el.getClientRects().length > 0,
            drawn: r.width > 0 && r.height > 0 && st.visibility !== 'hidden' && parseFloat(st.opacity) > 0,
            own: Boolean(hit && el.contains(hit)), inOffer: Boolean(hit && offer?.contains(hit)),
            hitBy: hit ? (hit.closest('button')?.getAttribute('aria-label') || hit.className) : null}; };
    return {keyboard: document.body.classList.contains('keyboard-open'), layout: document.documentElement.dataset.layout,
        kind: area.closest('[data-short-room]')?.getAttribute('data-short-room') ?? null,
        reply: Boolean(area.querySelector('.chat-quote--composer')), files: area.querySelectorAll('.attach-badge').length,
        barBottom: bar.getBoundingClientRect().bottom, areaTop: area.getBoundingClientRect().top,
        floatsInBar: area.closest('[data-floats-in-bar]')?.getAttribute('data-floats-in-bar') ?? null,
        downShown: area.querySelector('.chat-scroll-bottom-btn').classList.contains('visible'),
        down: meets(area.querySelector('.chat-scroll-bottom-btn')), back: meets(wrap.querySelector('.rw-back')),
        offer: meets(offer), insert: meets(offer?.querySelector('button[aria-label="Insert"]')),
        panic: meets(bar.querySelector('[data-chat-command="panic"]')).own};
}"""


@pytest.mark.parametrize('case', [(390, 844, 230), (1180, 820, 236)], ids=['stack-390x230', 'docked-1180x236'])
def test_a_staged_reply_alone_that_takes_the_band_under_the_bar_leaves_nothing_floating_in_it(shell_ui, case):
    """A staged reply alone, no files, and a draft typed with the keyboard up (review H3): a phone at 230 px and a
    docked tablet at 236 px, neither room short (each keeps 164 px under its bar), whose composer with the reply and a
    draft leaves less than ↓'s height of band under the bar. Back to reading (a press on a work row left a passage), ↓
    and a waiting dictation's offer would stand in the bar's band, where the bar takes their press: none is drawn there,
    ↓ among the tablet's capsules stands below the bar, is drawn and takes its press, and a press at Panic's centre
    meets Panic. Before, only a short room hid them: Back to reading and the offer were drawn under the bar, a press on
    them meeting the bar. Once the keyboard goes down all three are drawn below the bar and take their press."""
    width, height, visible = case
    page, field = work_row_room(shell_ui, width=width, height=height, visible=visible, staged='reply', direction='ltr')
    area = page.locator('#chat-input-area')
    page.evaluate(OFFER, {'id': 'chat-input', 'text': DICTATED})
    still(page)
    area.locator('.chat-scroll-bottom-btn').evaluate("b => b.classList.add('visible')")  # as reading back shows it
    still(page)  # ↓'s own fade in
    name = f'reply-band-{width}x{visible}-{shell_ui["engine"]}'
    typing = page.evaluate(BAR_BAND, 'chat-input')
    facts(name, typing)
    docked_frame(page, name)
    assert typing['keyboard'] and typing['kind'] is None and typing['reply'] and typing['files'] == 0, typing
    assert typing['downShown'] and typing['back']['laid'] and typing['offer']['laid'], ('all three are shown', typing)
    assert typing['back']['top'] < typing['barBottom'] - 0.5, ('the case: no band under the bar for ↓\'s height', typing)
    assert typing['panic'], ('a press at Panic\'s centre meets Panic', typing)
    for control in ('down', 'back', 'offer'):  # drawn exactly where wholly below the bar, and then taking its press
        seen = typing[control]
        below = seen['top'] >= typing['barBottom'] - 0.5
        assert seen['drawn'] == below and (not below or seen['own']), (control, typing)
    assert not typing['insert']['drawn'] or typing['insert']['own'], typing
    field.blur()  # the keyboard down: the composer leaves the band, all three drawn below the bar
    page.evaluate('h => window.__viewport(h)', height)
    still(page)
    area.locator('.chat-scroll-bottom-btn').evaluate("b => b.classList.add('visible')")  # as reading back shows it
    still(page)
    rested = page.evaluate(BAR_BAND, 'chat-input')
    facts(f'{name}-keyboard-down', rested)
    assert not rested['keyboard'] and rested['kind'] is None and rested['panic'], rested
    for control in ('down', 'back', 'offer', 'insert'):  # ↓ and Back to reading may lie under the waiting offer's sheet
        seen = rested[control]
        assert seen['drawn'] and seen['top'] >= rested['barBottom'] - 0.5, (control, rested)
        assert seen['own'] or (control in ('down', 'back') and seen['inOffer']), (control, rested)


# At rest: what a press at the centre of the room's Panic (measured only, never pressed) and of the field meets.
RESTING = """id => {
    const area = document.getElementById(id.replace(/input$/, 'input-area'));
    const room = area.closest('.project-panel') || document.getElementById('page-chat');
    const meets = el => { const r = el.getBoundingClientRect();
        const hit = document.elementFromPoint((r.left + r.right) / 2, (r.top + r.bottom) / 2);
        return {top: r.top, bottom: r.bottom, own: Boolean(hit && el.contains(hit)),
            hitBy: hit ? (hit.closest('button')?.getAttribute('aria-label') || hit.className) : null}; };
    return {panic: meets(room.querySelector('[data-chat-command="panic"]')), field: meets(document.getElementById(id))};
}"""


@pytest.mark.parametrize('direction', ['ltr', 'rtl'])
@pytest.mark.parametrize('size', [(874, 402, 150, 3, None), (667, 375, 180, 3, None), (568, 320, 150, 3, 'rest'),
                                  (960, 420, 210, 21, None)],
                         ids=['docked-874x402', 'stack-667x375', 'stack-568x320', 'docked-960x420-21-lines'])
def test_once_the_keyboard_goes_down_a_full_composer_leaves_panic_and_its_floats_below_the_bar(shell_ui, size, direction):
    """A phone held sideways (docked at 874 x 402 and 960 x 420, stacked at 667 x 375 and 568 x 320) typed a draft
    (of 21 lines at 960) with a staged reply and four long files while Back to reading was shown, then put the keyboard
    away (#4683). At rest the composer keeps ↓'s place under the bar: its field gives way, to one line, while the files
    lack their strip's one row, and a room short for them even so (568) scrolls them in its short-room form. Idle, a
    press at Panic's centre meets Panic (measured, never pressed); ↓ as reading back shows it and Back to reading stand
    whole below the bar and take their press; every file's × (in its own scroll), the reply's cancel, the field and Send
    stay in reach. A dictation that arrived while typing still waits: its sheet would reach under the bar, so it keeps
    to that band in one row below the bar, its words read where a press meets them, its first line as it shows and its
    last scrolled to, Insert, Copy and Discard each taking its press, Panic and the composer still in reach. Before, the
    resting composer reached the bar: the offer's top stood 125 px above the window at 874, a press at Panic meeting the
    offer there and ↓ at 667; capped under the bar, its strip then kept 6 px at 568 and 28.9 px at 960, every × clipped.
    Left to right and right to left."""
    width, height, visible, lines, kind = size
    page, field = work_row_room(shell_ui, width=width, height=height, visible=visible, staged=True, direction=direction)
    if lines > 3:  # a longer draft than the room's own three lines: the field at its cap
        field.fill('\n'.join(f'Editing row {n}' for n in range(lines)))
        still(page)
    name = f'rest-{width}x{height}-{direction}-{shell_ui["engine"]}'

    def keyboard_down(label):
        field.blur()
        page.evaluate('h => window.__viewport(h)', height)
        page.wait_for_function("!document.body.classList.contains('keyboard-open')")
        still(page)
        shot(page, f'{name}-{label}')

    def in_reach(label):  # the composer's own parts and Panic, at rest
        staged, resting = page.evaluate(STAGED, 'chat-input'), page.evaluate(RESTING, 'chat-input')
        facts(f'{name}-{label}', {'staged': staged, 'resting': resting})
        assert not staged['keyboard'] and staged['kind'] == kind and len(staged['removes']) == 4, (label, staged)
        assert all(remove['whole'] and remove['reached'] for remove in staged['removes']), (label, staged)
        assert staged['cancel'] and staged['cancel']['whole'] and staged['cancel']['reached'], (label, staged)
        assert staged['send'] and resting['field']['own'] and resting['panic']['own'], (label, staged, resting)

    keyboard_down('idle')
    in_reach('idle')
    page.locator('#chat-input-area .chat-scroll-bottom-btn').evaluate("b => b.classList.add('visible')")  # reading back
    still(page)
    idle = {control: page.evaluate(FLOATS, {'id': 'chat-input', 'control': control}) for control in ('down', 'back')}
    facts(f'{name}-idle-floats', idle)
    for control, seen in idle.items():
        place = seen['place']
        assert seen['panic'] and place['drawn'] and place['whole'] and place['reached'], (control, seen)
        assert place['top'] >= seen['barBottom'] - 0.5, ('below the bar', control, seen)
    field.focus()  # the keyboard up again; a dictation lands after the draft changed
    page.evaluate('h => window.__viewport(h)', visible)
    page.wait_for_function("document.body.classList.contains('keyboard-open')")
    still(page)
    page.evaluate(OFFER, {'id': 'chat-input', 'text': LONG_DICTATED})
    still(page)
    keyboard_down('offer')
    first = page.evaluate(OFFER_LINES, 'chat-input')
    page.locator('#chat-input-area .voice-offer-text').evaluate('b => { b.scrollTop = b.scrollHeight; }')
    still(page)
    last = page.evaluate(OFFER_LINES, 'chat-input')
    waiting = page.evaluate(OFFER_PRESS, 'chat-input')
    facts(f'{name}-offer', {'first': first, 'last': last, 'waiting': waiting})
    assert first['scrolls'] and waiting['offer'], ('the offer waits, its words scrolling in its row', first, waiting)
    assert first['noteEndsLTR'] and last['wordsEndLTR'], ('English punctuation follows the words in either shell', first, last)
    assert first['accessible'] and last['accessible'], ('the scrolling words remain a named keyboard stop', first, last)
    for seen, line in ((first, first['lines'][0]), (last, last['lines'][-1])):
        assert seen['offerTop'] >= seen['barBottom'] - 0.5, ('the offer below the bar', seen)
        assert line['inBody'] and line['top'] >= seen['barBottom'] - 0.5 and all(p == 'words' for p in line['points']), seen
    assert len(waiting['actions']) == 3 and all(action['own'] for action in waiting['actions']), waiting
    for control in ('back', 'down'):  # under the offer they are its; elsewhere their own
        seen = waiting[control]
        assert not seen['drawn'] or (seen['inOffer'] if seen['under'] else seen['own']), (control, waiting)
    in_reach('offer')


# The sidebar scrolled to its end (the column, or its Projects list where that is the one scroller): its height, the
# keyboard, its foot's places and its last Project row, each with whether a press at its middle in sight reaches it.
SIDEBAR_END = """visible => {
    const sidebar = document.getElementById('primary-sidebar'), list = sidebar.querySelector('.nav-projects-list');
    for (const el of [sidebar, list]) if (el) el.scrollTop = el.scrollHeight;
    const reached = el => { const r = el.getBoundingClientRect(), x = (r.left + r.right) / 2, y = (r.top + r.bottom) / 2;
        const hit = y >= 0 && y < visible ? document.elementFromPoint(x, y) : null;
        return {top: r.top, bottom: r.bottom, reached: Boolean(hit && el.contains(hit))}; };
    const rows = [...sidebar.querySelectorAll('.nav-project-row')].filter(el => el.getClientRects().length);
    return {height: sidebar.getBoundingClientRect().height, keyboard: document.body.classList.contains('keyboard-open'),
        foot: [...sidebar.querySelectorAll('.nav-rail-system button')].filter(el => el.getClientRects().length).map(reached),
        last: rows.length ? reached(rows.at(-1)) : null, rows: rows.length};
}"""


def test_a_finger_s_docked_sidebar_follows_a_shorter_view_without_a_keyboard(shell_ui):
    """A visual viewport 110 px short of a sideways phone's 402 is no keyboard (keyboard_viewport.js keyboardShort): the
    room follows it, and so does the sidebar (review N3): scrolled to its end, its foot's places are in sight and take
    their press. Only a keyboard open outside the sidebar keeps it the window's height."""
    page, field, field_id = docked_room(shell_ui, False, width=874, height=402, touch=True)
    page.evaluate('window.__viewport(292)')
    still(page)
    end = page.evaluate(SIDEBAR_END, 292)
    facts(f'docked-sidebar-292-{shell_ui["engine"]}', end)
    assert not end['keyboard'] and round(end['height']) == 292, end
    assert end['foot'] and all(place['reached'] and place['bottom'] <= 292.5 for place in end['foot']), end


@pytest.mark.parametrize('size', [(874, 402, 150), (1180, 820, 420)], ids=['sideways-150', 'tablet-420'])
def test_find_a_project_under_a_docked_finger_s_keyboard_brings_its_last_row_above_it(shell_ui, size):
    """Find a project focused under a finger's keyboard (review N3): the keyboard is open inside the sidebar, so the sidebar
    takes the visible height with the room, and scrolled to its end its last Project row is above the keyboard and takes
    its press."""
    width, height, visible = size
    page, field, field_id = docked_room(shell_ui, False, width=width, height=height, touch=True)
    page.locator('#primary-sidebar .nav-find-input').focus()
    page.evaluate('h => window.__viewport(h)', visible)
    page.wait_for_function("document.body.classList.contains('keyboard-open')")
    still(page)
    end = page.evaluate(SIDEBAR_END, visible)
    facts(f'docked-find-a-project-{width}x{visible}-{shell_ui["engine"]}', end)
    assert end['keyboard'] and round(end['height']) == visible and end['last'], end
    assert end['last']['reached'] and end['last']['bottom'] <= visible + 0.5, end


@pytest.mark.parametrize('project_room', [False, True], ids=['main', 'project'])
@pytest.mark.parametrize('size', [(874, 402, 150), (874, 402, 292), (1180, 820, 420)],
                         ids=['sideways-150', 'sideways-292', 'tablet-420'])
def test_a_mouse_s_docked_room_keeps_the_window_s_height(shell_ui, size, project_room):
    """A desk with a mouse or a trackpad never meets a soft keyboard: the same shorter visual viewport moves nothing."""
    width, height, visible = size
    page, field, field_id = docked_room(shell_ui, project_room, width=width, height=height, touch=False)
    rest_state = page.evaluate(DOCKED, field_id)
    field.focus()
    page.evaluate('h => window.__viewport(h)', visible)
    still(page)
    typing = page.evaluate(DOCKED, field_id)
    facts(f'docked-mouse-{width}x{height}-{visible}-{"project" if project_room else "main"}-{shell_ui["engine"]}',
          {'rest': rest_state, 'typing': typing})
    assert (typing['layout'], typing['pointer'], typing['vvh']) == ('docked', 'fine', '100dvh'), typing
    assert round(typing['room']['height']) == height and not typing['keyboard'], typing
    assert typing['room'] == rest_state['room'] and typing['sidebar'] == rest_state['sidebar'], (rest_state, typing)


# ---- Existing user-facing room, reading-place, gesture, short-room, and caret tests ----

@pytest.mark.parametrize('theme', ['light', 'dark'])
@pytest.mark.parametrize('project_room', [False, True], ids=['main', 'project'])
def test_a_short_phone_viewport_keeps_the_composer_and_room_and_asks_for_writing_assistance(shell_ui, theme, project_room):
    page = phone(shell_ui)
    page.route('**/api/chat/history**', lambda route: route.fulfill(json=history([LONG_LINE * 2] * 12)))
    page.add_init_script(f"localStorage.setItem('ouroboros.theme', '{theme}')")
    page.goto(shell_ui['url'])
    page.locator('#chat-messages[data-history-hydrated="true"]').wait_for()
    field, field_id = room_field(page, project_room)
    assert (field.get_attribute('autocorrect'), field.get_attribute('autocapitalize'),
            field.get_attribute('spellcheck')) == ('on', 'sentences', 'true')
    page.evaluate('window.__viewport(250)')
    settle(page)
    assert not page.evaluate("document.body.classList.contains('keyboard-open')")
    page.evaluate('window.__viewport(844)')
    settle(page)
    field.focus()
    page.evaluate('window.__viewport(250)')
    page.wait_for_function("document.body.classList.contains('keyboard-open')")
    measured = {}
    for label, text in [('short', 'A normal message'), ('long', '\n'.join(['A long draft with wrapped words'] * 12)),
                        ('short-again', 'Short again')]:
        field.fill(text)
        settle(page)
        settle(page)
        measured[label] = page.evaluate(GEOMETRY, field_id)
        geometry = measured[label]
        assert geometry['areaBottom'] <= 251 and geometry['feed'] > 0 and not geometry['folded'], geometry
        assert geometry['field'] <= geometry['cap'] + 1 and geometry['sideways'] <= 1 and geometry['scrollY'] == 0, geometry
        if label == 'long':
            shot(page, f'keyboard-250-long-draft-{"project" if project_room else "main"}-{theme}-{shell_ui["engine"]}',
                 {'x': 0, 'y': 0, 'width': 390, 'height': 250})
    assert measured['long']['cap'] == 62
    assert measured['long']['field'] > measured['short']['field']
    name = f'keyboard-250-{"project" if project_room else "main"}-{theme}-{shell_ui["engine"]}'
    facts(name, measured)
    shot(page, name, {'x': 0, 'y': 0, 'width': 390, 'height': 250})
    page.evaluate('window.__viewport(844)')
    field.blur()
    settle(page)
    rested = page.evaluate(GEOMETRY, field_id)
    assert not rested['keyboard'] and rested['cap'] == 140 and rested['body'] == 844 and rested['scrollY'] == 0, rested
    assert field.input_value() == 'Short again'
    shot(page, f'room-after-keyboard-{"project" if project_room else "main"}-{theme}-{shell_ui["engine"]}')


@pytest.mark.parametrize(('project_room', 'latest'), [
    pytest.param(False, False, id='main-reading'), pytest.param(False, True, id='main-latest'),
    pytest.param(True, False, id='project-reading'),
])
def test_settling_telegram_viewport_keeps_the_same_line_in_place(shell_ui, project_room, latest):
    texts = [f'Saved line {i}.' for i in range(24)]
    page, field, field_id = loaded_telegram_room(shell_ui, project_room, True, texts)
    feed = page.locator('#' + field_id.replace('input', 'messages'))
    line = feed.get_by_text(texts[-1] if latest else texts[12], exact=True)
    if not latest:
        feed.dispatch_event('wheel', {'deltaY': -200})
        settle(page)
        line.evaluate("el => el.scrollIntoView({block: 'center'})")
        still(page)
        assert feed.evaluate('f => f.scrollHeight - f.clientHeight - f.scrollTop') > 48
    field.fill('A draft')
    page.evaluate('window.__viewport(634)')
    still(page)

    samples = {}
    for height in (634, 633, 632):
        if height != 634:
            page.evaluate('height => window.__viewport(height)', height)
            still(page)
        rect = line.evaluate("""el => {
            const text = document.createTreeWalker(el, NodeFilter.SHOW_TEXT).nextNode();
            const range = document.createRange();
            range.selectNodeContents(text);
            return range.getBoundingClientRect().toJSON();
        }""")
        fit = page.evaluate(FIT, field_id)
        edge_gap = feed.evaluate('f => f.scrollHeight - f.clientHeight - f.scrollTop')
        assert fit['focused'] and fit['scrollY'] == 0 and rect['height'] > 0 and rect['width'] > 0, (height, rect, fit)
        samples[height] = edge_gap if latest else rect['top']
        assert fit['clearTop'] - 0.5 <= rect['top'] and rect['bottom'] <= fit['clearBottom'] + 0.5, (samples, rect, fit)
    if latest:
        assert all(abs(gap) <= 1.5 for gap in samples.values()), samples
    else:
        assert max(samples.values()) - min(samples.values()) <= 2, samples
    if not latest:
        page.evaluate('window.__viewport(508)')
        still(page)
        fit = page.evaluate(FIT, field_id)
        rows = feed.locator('.chat-bubble').evaluate_all('els => els.map(el => el.getBoundingClientRect().toJSON())')
        assert fit['underBar'] and any(r['top'] < fit['clearTop'] - fit['edge'] and r['bottom'] > 47 for r in rows), fit
        assert fit['underComposer'] and any(r['bottom'] > fit['composerTop'] and r['top'] < fit['composer'] for r in rows), fit


@pytest.mark.parametrize('project_room', [False, True], ids=['main', 'project'])
def test_a_line_read_near_the_feeds_end_is_back_in_place_when_the_keyboard_returns(shell_ui, project_room):
    texts = [f'Saved line {i}.' for i in range(24)]
    page, field, field_id = loaded_telegram_room(shell_ui, project_room, True, texts)
    feed = page.locator('#' + field_id.replace('input', 'messages'))
    line = feed.get_by_text(texts[-4], exact=True)
    field.fill('A draft')
    field.focus()
    page.evaluate('window.__viewport(250)')
    still(page)
    feed.dispatch_event('wheel', {'deltaY': -200})
    settle(page)
    feed.evaluate("(f, [text, top]) => { const el = [...f.querySelectorAll('.chat-bubble .message')].find(m => m.textContent.trim() === text);"
                  " f.scrollTop += el.getBoundingClientRect().top - top; }", [texts[-4], page.evaluate(FIT, field_id)['clearTop'] + 4])
    still(page)

    def place():
        return {'y': line.evaluate('el => el.getBoundingClientRect().top'),
                'toEnd': feed.evaluate('f => f.scrollHeight - f.clientHeight - f.scrollTop')}

    samples = {'read': place()}
    page.evaluate('window.__viewport(844)')
    still(page)
    samples['away'] = place()
    field.focus()
    page.evaluate('window.__viewport(250)')
    still(page)
    samples['back'] = place()
    fit = page.evaluate(FIT, field_id)
    facts(f'reading-place-keyboard-round-trip-{"project" if project_room else "main"}-{shell_ui["engine"]}', samples)
    assert samples['read']['toEnd'] > 48, samples
    assert samples['away']['y'] - samples['read']['y'] > 100, samples
    assert abs(samples['back']['y'] - samples['read']['y']) <= 2, samples
    assert fit['clearTop'] - 0.5 <= samples['back']['y'] < fit['clearBottom'], (samples, fit)


@pytest.mark.parametrize('latest', [False, True], ids=['reading', 'live-end'])
def test_a_long_telegram_feed_stays_placed_without_scanning_its_rows_on_keyboard_resize(shell_ui, latest):
    texts = [f'Saved sample {i}, blue and green.' for i in range(240)]
    scene = history(texts)
    scene['coverage']['upper']['chat'] = scene['coverage']['spans']['chat']['to'] = len(texts)
    page = telegram_phone(shell_ui, fullscreen=True)
    page.route('**/api/chat/history**', lambda route: route.fulfill(json=scene))
    held = None  # the state reads left unanswered while the steps run

    def state(route):
        if held is None: route.fulfill(json={'supervisor_ready': True, 'projects': []})
        else: held.append(route)

    page.route('**/api/state', state)
    page.goto(shell_ui['url'])
    feed = page.locator('#chat-messages')
    feed.locator('[data-history-id="chat:239"]').wait_for()
    page.evaluate('window.__viewport(844)')
    still(page)
    feed.evaluate("el => el.style.setProperty('overflow-anchor', 'none')")
    if not latest:
        feed.dispatch_event('wheel', {'deltaY': -300})
        settle(page)
        feed.locator('[data-history-id="chat:179"]').evaluate(
            'el => { el.parentElement.scrollTop += el.getBoundingClientRect().top - 200; }')
        still(page)
    page.locator('#chat-input').fill('A draft for testing.')
    still(page)
    # The room reads the state every 3 s on its own clock (app.js pollShownRoomState) and, on a slow runner, inside a
    # step: its write re-anchors the feed by every row (~1200 reads; a resize asks none). Its next read waits unanswered
    # across the steps, and none other is asked while it does; whatever a step itself reads still counts.
    held = []
    with page.expect_request('**/api/state', timeout=10_000):
        pass
    samples = feed.evaluate("""async (feed, latest) => {
        const rows = new Set(feed.querySelectorAll(':scope > [data-history-id]'));
        const row = feed.querySelector(`[data-history-id="chat:${latest ? 239 : 179}"]`);
        const input = document.querySelector('#chat-input'), area = document.querySelector('#chat-input-area');
        const rect = Element.prototype.getBoundingClientRect;
        const placement = () => ({top: rect.call(row).top, bottom: rect.call(row.querySelector('.msg-time')).bottom,
            composer: rect.call(area).top, edge: feed.scrollHeight - feed.clientHeight - feed.scrollTop,
            focused: document.activeElement === input, open: document.body.classList.contains('keyboard-open')});
        const rest = placement(), steps = [];
        let reads = 0;
        Element.prototype.getBoundingClientRect = function() {
            if (rows.has(this)) reads++;
            return rect.call(this);
        };
        try {
            for (const h of [700, 634, 633, 632, 560, 508, 508, 'blur', 560, 634, 700, 844]) {
                reads = 0;
                if (h === 'blur') input.blur(); else window.__viewport(h);
                const syncReads = reads, sync = placement();
                await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
                steps.push({h, syncReads, reads, sync, ...placement()});
            }
            return {rows: rows.size, rest, steps};
        } finally { Element.prototype.getBoundingClientRect = rect; }
    }""", latest)
    routes, held = held, None
    for route in routes:
        route.fulfill(json={'supervisor_ready': True, 'projects': []})
    facts(f'keyboard-long-feed-{"latest" if latest else "reading"}-{shell_ui["engine"]}', samples)
    assert samples['rows'] == 240
    assert [step['open'] for step in samples['steps'][:4]] == [False, False, False, True], samples
    assert all(step['focused'] for step in samples['steps'][:7]), samples
    assert not samples['steps'][-1]['focused'] and not samples['steps'][-1]['open'], samples
    for step in samples['steps']:
        assert step['syncReads'] <= 24 and step['reads'] <= 48, step
        for place in (step['sync'], step) if step['h'] != 'blur' else (step,):
            assert place['bottom'] <= place['composer'] + 1, (step['h'], place)
            if latest:
                assert abs(place['edge']) <= 1, (step['h'], place)
            else:
                assert abs(place['top'] - samples['rest']['top']) <= 1, (step['h'], place)


@pytest.mark.parametrize('reading', [False, True], ids=['latest', 'reading'])
def test_crossing_the_keyboard_threshold_by_1px_keeps_the_reading_place_and_draft_scroll(shell_ui, reading):
    """Crossing 25% of 667 px (501 -> 500) toggles cosmetic keyboard-open: reading history stays within 2 px (never
    jumping by the composer padding change), a reader at the bottom stays at the bottom, and draft scroll is kept."""
    texts = [f'Saved line {i}. ' + LONG_LINE for i in range(28)]
    page, field, field_id = loaded_telegram_room(shell_ui, False, True, texts, height=667)
    row_idx = 12 if reading else None
    target_y = scroll_row_to(page, field_id, row_idx, 190) if reading else None
    field.fill('\n'.join(['A long message draft to be written'] * 15))
    still(page)
    assert page.evaluate(FIT, field_id)['cap'] == 140
    samples = []
    for height in (501, 500):
        page.evaluate('h => window.__viewport(h)', height)
        still(page)
        if not samples:
            field.evaluate('f => { f.setSelectionRange(f.value.length, f.value.length); f.scrollTop = 38; }')
        fit = page.evaluate(FIT, field_id)
        contract = page.evaluate(ROOM_CONTRACT, {'id': field_id, 'rowIndex': row_idx})
        assert field.evaluate('f => f.scrollHeight - f.clientHeight > 100 && Math.abs(f.scrollTop - 38) <= 1')
        assert_contract(contract, vvh=height, reading_y=target_y, at_bottom=not reading)
        samples.append({**fit, 'lineTop': contract['lineTop'], 'edgeGap': contract['edge']})
    before, after = samples
    assert [before['keyboard'], after['keyboard']] == [False, True], samples
    assert all(s['unreached'] == [] and (reading or (s['lastLine'] and s['foot'])) for s in samples), samples
    if reading:
        assert abs(after['lineTop'] - before['lineTop']) <= 2, samples


@pytest.mark.parametrize('partial', ['opening', 'closing'])
def test_refocus_during_partial_keyboard_motion_keeps_the_room_and_draft(shell_ui, partial):
    page, field, field_id = loaded_telegram_room(shell_ui, False, True, [LONG_LINE] * 12)
    field.fill('Keep my draft.')
    if partial == 'opening':
        page.evaluate('window.__viewport(650)')
        assert not page.evaluate(GEOMETRY, field_id)['keyboard']
    else:
        page.evaluate('window.__layoutViewport(508)')
        assert page.evaluate(GEOMETRY, field_id)['keyboard']
    page.evaluate("""async ({id, partial}) => {
        const field = document.getElementById(id);
        field.blur();
        if (partial === 'closing') window.__layoutViewport(667);
        await new Promise(requestAnimationFrame);
        field.focus();
        if (partial === 'opening') window.__viewport(508);
        else window.__layoutViewport(480);
    }""", {'id': field_id, 'partial': partial})
    still(page)
    expected = 508 if partial == 'opening' else 480
    state = page.evaluate(FIT, field_id)
    assert state['focused'] and state['keyboard'] and state['room'] == expected and state['scrollY'] == 0, state
    assert state['unreached'] == [] and field.input_value() == 'Keep my draft.'


def test_refocus_while_the_telegram_viewport_is_still_short_keeps_the_draft_sendable(shell_ui):
    page, field, field_id, draft = keyboard_room(shell_ui, False, fullscreen=True)
    still(page)
    before = page.evaluate(FIT, field_id)
    field.blur()
    still(page)
    field.focus()
    still(page)
    after = page.evaluate(FIT, field_id)
    assert after['focused'] and after['keyboard'] and after['viewport'] == 508 and after['scrollY'] == 0, after
    assert after['clearHeight'] == pytest.approx(before['clearHeight'], abs=1) and after['unreached'] == [], after
    assert field.input_value() == draft
    page.locator('#chat-send').tap()
    sent = page.locator('#chat-messages .chat-bubble.user .message').last
    assert sent.inner_text() == draft
    assert field.input_value() == ''


PLUS_MENU = """id => {
    const field = document.getElementById(id), area = document.getElementById(id.replace(/input$/, 'input-area'));
    const plus = area.querySelector('[data-composer-plus]').getBoundingClientRect();
    const menu = document.querySelector('body > .chat-plus-menu'), sheet = menu.getBoundingClientRect();
    const items = [...menu.querySelectorAll('[role=menuitem]')];
    items.at(-1).scrollIntoView({block: 'nearest'});
    const last = items.at(-1).getBoundingClientRect();
    return {top: sheet.top, bottom: sheet.bottom, plusTop: plus.top, items: items.length,
        lastShows: last.top >= sheet.top - 0.5 && last.bottom <= sheet.bottom + 0.5,
        focused: document.activeElement === field, keyboard: document.body.classList.contains('keyboard-open')};
}"""


@pytest.mark.parametrize('fullscreen', [False, True], ids=['expanded', 'fullscreen'])
@pytest.mark.parametrize('project_room', [False, True], ids=['main', 'project'])
def test_a_short_keyboard_under_telegrams_fullscreen_band_keeps_history_the_composer_and_every_control(
        shell_ui, project_room, fullscreen):
    """At 250 px (and 210 px) a long draft keeps Send above the keyboard and leaves a readable message band."""
    page, field, field_id, draft = keyboard_room(shell_ui, project_room, fullscreen)
    measured = {'rising': page.evaluate(FIT, field_id)}
    page.evaluate('window.__viewport(250)')
    still(page)
    name = f'keyboard-250-{"fullscreen" if fullscreen else "expanded"}-{"project" if project_room else "main"}-{shell_ui["engine"]}'
    measured['keyboard'] = page.evaluate(FIT, field_id)
    shot(page, name, {'x': 0, 'y': 0, 'width': 390, 'height': 250})
    page.locator(f'#{field_id}').locator('xpath=ancestor::*[contains(@class,"chat-input-wrap")]') \
        .locator('[data-composer-plus]').click()
    page.locator('body > .chat-plus-menu').wait_for()
    page.locator('body > .chat-plus-menu').evaluate('m => Promise.all(m.getAnimations().map(a => a.finished.catch(() => null)))')
    measured['plus'] = page.evaluate(PLUS_MENU, field_id)
    shot(page, f'{name}-plus', {'x': 0, 'y': 0, 'width': 390, 'height': 250})
    page.keyboard.press('Escape')
    page.locator('body > .chat-plus-menu').wait_for(state='detached')
    settle(page)
    field.evaluate('e => e.setSelectionRange(e.value.length, e.value.length)')
    page.keyboard.type(' and more')
    settle(page)
    settle(page)
    measured['typed'] = page.evaluate(FIT, field_id)
    page.evaluate('window.__viewport(844)')
    field.blur()
    still(page)
    measured['rested'] = page.evaluate(FIT, field_id)
    field.focus()
    page.evaluate('window.__viewport(250)')
    page.wait_for_function("document.body.classList.contains('keyboard-open')")
    still(page)
    measured['again'] = page.evaluate(FIT, field_id)
    page.evaluate('window.__viewport(508)')
    still(page)
    measured['grown'] = page.evaluate(FIT, field_id)
    shot(page, f'{name}-grown', {'x': 0, 'y': 0, 'width': 390, 'height': 508})
    page.evaluate('window.__viewport(250)')
    still(page)
    measured['shrunk'] = page.evaluate(FIT, field_id)
    page.evaluate('window.__pinch()')
    settle(page)
    settle(page)
    measured['pinched'] = page.evaluate(FIT, field_id)
    facts(name, measured)
    band = 93 if fullscreen else 0
    for state in ('rising', 'grown'):
        fit = measured[state]
        assert fit['lastLine'] and fit['foot'] and fit['unreached'] == [] and fit['composer'] <= 508, (state, fit)
        assert fit['underBar'] and fit['underComposer'] and abs(fit['bottomSeam']) <= 2, (state, fit)
        assert fit['edge'] == 0 and fit['scrollY'] == 0, (state, fit)
        assert fit['keyboard'] and fit['focused'] and not fit['folded'] and fit['capsules'] == 4, (state, fit)
    menu = measured['plus']
    assert menu['top'] >= band + 8 - 0.5 and menu['bottom'] <= menu['plusTop'] - 4 + 0.5, f'"+" clears the band: {menu}'
    assert menu['focused'] and menu['keyboard'] and menu['items'] >= 1 and menu['lastShows'], menu
    for state in ('keyboard', 'typed', 'again', 'shrunk', 'pinched'):
        fit = measured[state]
        assert fit['room'] == 250 and fit['composer'] <= 250 and fit['send'] <= 250 and fit['scrollY'] == 0, (state, fit)
        assert fit['folded'] == fullscreen and fit['capsules'] == (0 if fullscreen else 4), (state, fit)
        assert fit['keyboard'] and fit['focused'] and fit['unreached'] == [], (state, fit)
        assert fit['controls'] >= (4 if fullscreen else (7 if project_room else 6)), (state, fit)
        assert fit['barTop'] >= (47 if fullscreen else 0), f'the bar stands under the status bar: {state} {fit}'
        assert fit['underBar'] and fit['underComposer'] and abs(fit['bottomSeam']) <= 2, (state, fit)
        assert fit['foot'] and fit['lastLine'] and fit['edge'] == 0 and fit['clearHeight'] >= 59.5, (state, fit)
        assert 33 <= fit['field'] <= fit['cap'] + 1 and fit['sideways'] <= 0, (state, fit)
    assert measured['again'] == measured['typed']
    assert measured['shrunk'] == measured['again']
    assert measured['pinched'] == measured['shrunk']
    rested = measured['rested']
    assert not rested['keyboard'] and rested['cap'] == 140 and rested['field'] == 140, rested
    assert not rested['folded'] and rested['capsules'] == 4 and rested['edge'] == 0, rested
    assert field.input_value() == draft + ' and more'
    if not fullscreen:
        assert measured['keyboard']['cap'] == 62 and measured['keyboard']['clearHeight'] == pytest.approx(60, abs=0.5)


CAPSULE = """id => {
    const wrap = document.getElementById(id.replace(/input$/, 'input-area')).querySelector('.chat-input-wrap');
    const open = wrap.querySelector('.chat-toolbar-row [data-open="true"]');
    return {folded: 'folded' in wrap.dataset,
        open: Boolean(open) && open.getClientRects().length > 0 && getComputedStyle(open).visibility !== 'hidden',
        focused: document.activeElement === document.getElementById(id),
        keyboard: document.body.classList.contains('keyboard-open')};
}"""


@pytest.mark.parametrize('height', [250, 340])
@pytest.mark.parametrize('project_room', [False, True], ids=['main', 'project'])
def test_an_open_capsule_in_a_low_keyboard_room_keeps_the_bar_in_reach_and_folds_the_row_once_closed(
        shell_ui, project_room, height):
    page, field, field_id, draft = keyboard_room(shell_ui, project_room, fullscreen=True)
    page.evaluate('window.__viewport(844)')
    field.blur()
    still(page)
    area = '#' + re.sub(r'input$', 'input-area', field_id)
    page.locator(f'{area} .chat-effort-range .chat-capsule-head').click()
    page.locator(f'{area} .chat-toolbar-row [data-open="true"]').wait_for()
    field.focus()
    page.evaluate(f'window.__viewport({height})')
    page.wait_for_function("document.body.classList.contains('keyboard-open')")
    still(page)
    name = f'keyboard-{height}-fullscreen-open-capsule-{"project" if project_room else "main"}-{shell_ui["engine"]}'
    measured = {'open': {**page.evaluate(CAPSULE, field_id), **page.evaluate(FIT, field_id)}}
    shot(page, name, {'x': 0, 'y': 0, 'width': 390, 'height': height})
    field.click()
    page.locator(f'{area} .chat-toolbar-row [data-open="true"]').wait_for(state='detached')
    still(page)
    measured['closed'] = {**page.evaluate(CAPSULE, field_id), **page.evaluate(FIT, field_id)}
    shot(page, f'{name}-closed', {'x': 0, 'y': 0, 'width': 390, 'height': height})
    facts(name, measured)
    opened, closed = measured['open'], measured['closed']
    assert (opened['folded'], opened['open'], opened['focused'], opened['keyboard']) == (False, True, True, True), opened
    assert opened['barUnreached'] == [] and opened['barTop'] >= 47 and opened['send'] <= height, opened
    assert (closed['open'], closed['focused'], closed['keyboard']) == (False, True, True), closed
    assert closed['folded'] == (height == 250) and closed['unreached'] == [] and closed['send'] <= height, closed
    assert closed['lastLine'] and closed['foot'] and closed['clearHeight'] >= 59.5, closed
    assert closed['capsules'] == (0 if height == 250 else 4), closed
    assert field.input_value() == draft


def test_a_desk_window_as_low_as_the_short_room_never_folds_the_row(shell_ui):
    page = seed_page(shell_ui, 1280, 250)
    page.route('**/api/chat/history**', lambda route: route.fulfill(json=history([LONG_LINE * 2] * 12)))
    page.goto(shell_ui['url'])
    page.locator('#chat-messages[data-history-hydrated="true"]').wait_for()
    page.locator('#chat-input').focus()
    still(page)
    state = page.evaluate("""() => ({keyboard: document.body.classList.contains('keyboard-open'),
        folded: 'folded' in document.querySelector('#chat-input-area .chat-input-wrap').dataset,
        layout: document.documentElement.dataset.layout})""")
    facts(f'desk-250-{shell_ui["engine"]}', state)
    assert not state['folded'] and not state['keyboard'], state


SWIPE = """({id, touches}) => {
    const feed = document.getElementById(id);
    const send = (type, points) => {
        const event = new Event(type, {bubbles: true});
        Object.defineProperty(event, 'touches', {value: points.map(([clientX, clientY]) => ({clientX, clientY}))});
        feed.dispatchEvent(event);
    };
    for (const [type, points] of touches) send(type, points);
}"""


@pytest.mark.parametrize('project_room', [False, True], ids=['main', 'project'])
def test_the_phone_keyboard_goes_away_only_for_deliberate_older_reading(shell_ui, project_room):
    page = phone(shell_ui)
    page.route('**/api/chat/history**', lambda route: route.fulfill(json=history([LONG_LINE * 4] * 30)))
    page.goto(shell_ui['url'])
    page.locator('#chat-messages[data-history-hydrated="true"]').wait_for()
    field, field_id = room_field(page, project_room)
    feed_id = field_id.replace('input', 'messages')
    field.fill('This unsent draft must stay.')
    field.focus()
    page.evaluate('window.__viewport(320)')
    page.wait_for_function("document.body.classList.contains('keyboard-open')")
    focused = lambda: field.evaluate('e => document.activeElement === e')  # noqa: E731

    def swipe(*touches):
        page.evaluate(SWIPE, {'id': feed_id, 'touches': [list(item) for item in touches]})
        settle(page)

    page.evaluate("id => { const f = document.getElementById(id); f.scrollTop = 10; f.dispatchEvent(new Event('scroll')); }", feed_id)
    settle(page)
    assert focused()
    swipe(('touchstart', [[100, 150]]), ('touchmove', [[170, 152]]))
    assert focused()
    swipe(('touchstart', [[100, 150]]), ('touchmove', [[100, 80]]))
    assert focused()
    swipe(('touchstart', [[100, 150]]), ('touchstart', [[100, 150], [160, 260]]),
          ('touchmove', [[100, 190], [160, 300]]), ('touchmove', [[100, 240], [160, 330]]),
          ('touchmove', [[100, 300]]))
    assert focused(), 'a pinch never dismisses the keyboard'
    swipe(('touchstart', [[100, 150]]), ('touchmove', [[100, 220]]))
    page.wait_for_function('id => document.activeElement !== document.getElementById(id)', arg=field_id)
    assert field.input_value() == 'This unsent draft must stay.'
    page.evaluate('window.__viewport(844)')
    settle(page)
    shot(page, f'keyboard-dismissed-by-older-reading-{"project" if project_room else "main"}-{shell_ui["engine"]}')


def test_a_fresh_tap_after_a_swipe_reaches_its_button_and_a_pinch_never_swipes_to_reply(shell_ui):
    """Lifting after a swipe suppresses only that gesture's release click; an immediate fresh tap on a button lands
    without a 400 ms swallow window, and a magnified pinch does not trigger swipe-to-reply."""
    page, _, _ = loaded_browser_room(shell_ui, False, [f'Row {i}. ' + LONG_LINE for i in range(8)])
    # A magnified pinch sideways over a chat bubble does not stage a reply.
    page.evaluate('window.__pinch(true)')
    bubble = page.locator('#chat-messages .chat-bubble:not(.typing-bubble)').last
    box = bubble.bounding_box()
    y = box['y'] + box['height'] / 2
    page.evaluate("""({x, y}) => {
        const el = document.querySelector('#chat-messages .chat-bubble:not(.typing-bubble):last-of-type .message')
            || [...document.querySelectorAll('#chat-messages .chat-bubble:not(.typing-bubble) .message')].at(-1);
        const touch = (type, cx) => {
            const ev = new Event(type, {bubbles: true, cancelable: true});
            const pt = {identifier: 1, clientX: cx, clientY: y};
            Object.defineProperty(ev, 'touches', {value: type === 'touchend' ? [] : [pt]});
            Object.defineProperty(ev, 'changedTouches', {value: [pt]});
            el.dispatchEvent(ev);
        };
        touch('touchstart', x + 220);
        touch('touchmove', x + 120);
        touch('touchend', x + 120);
    }""", {'x': box['x'], 'y': y})
    settle(page)
    assert page.locator('#chat-input-area .chat-quote--composer').count() == 0, 'pinch never swipes to reply'
    page.evaluate('window.__pinch(false)')
    settle(page)

    # Swipe-to-reply on the bubble, release, and immediately (< 20 ms) tap "+" — the fresh tap must open the menu.
    opened = page.evaluate("""({x, y}) => {
        const el = [...document.querySelectorAll('#chat-messages .chat-bubble:not(.typing-bubble) .message')].at(-1);
        const touch = (type, cx) => {
            const ev = new Event(type, {bubbles: true, cancelable: true});
            const pt = {identifier: 2, clientX: cx, clientY: y};
            Object.defineProperty(ev, 'touches', {value: type === 'touchend' ? [] : [pt]});
            Object.defineProperty(ev, 'changedTouches', {value: [pt]});
            el.dispatchEvent(ev);
        };
        touch('touchstart', x + 220);
        touch('touchmove', x + 130);
        touch('touchend', x + 130);
        el.dispatchEvent(new MouseEvent('click', {bubbles: true, cancelable: true})); // release click swallowed
        const plus = document.querySelector('#chat-input-area [data-composer-plus]');
        plus.dispatchEvent(new Event('pointerdown', {bubbles: true})); // fresh tap starts immediately
        plus.click();
        return Boolean(document.querySelector('body > .chat-plus-menu'));
    }""", {'x': box['x'], 'y': y})
    assert opened, 'a fresh tap immediately after a swipe reaches its button'


CANCELABLE_SWIPE = """({target, ys}) => {
    const node = document.querySelector(target);
    const send = (type, y) => {
        const event = new Event(type, {bubbles: true, cancelable: true});
        Object.defineProperty(event, 'touches', {value: [{clientX: 150, clientY: y}]});
        node.dispatchEvent(event);
        return event.defaultPrevented;
    };
    send('touchstart', ys[0]);
    return ys.slice(1).map(y => send('touchmove', y));
}"""

BOX_PLACE = """({box, feed}) => {
    const b = document.getElementById('nested-box'), f = document.getElementById('chat-messages');
    b.scrollTop = box === 'end' ? b.scrollHeight : 0;
    f.scrollTop = feed === 'end' ? f.scrollHeight : feed;
    return {box: b.scrollTop, boxRoom: b.scrollHeight - b.clientHeight - b.scrollTop,
        feed: f.scrollTop, feedRoom: f.scrollHeight - f.clientHeight - f.scrollTop};
}"""


def test_a_swipe_from_a_box_at_its_end_moves_the_feed_until_the_page_edge(shell_ui):
    page, field, field_id = loaded_telegram_room(shell_ui, False, True, [LONG_LINE * 2] * 30)
    field.fill('Keep my draft.')
    page.evaluate('window.__viewport(508)')
    still(page)
    assert page.evaluate(GEOMETRY, field_id)['keyboard']
    middle = page.evaluate("""() => {
        const feed = document.getElementById('chat-messages'), box = document.createElement('div');
        box.id = 'nested-box';
        box.style.cssText = 'overflow-y: auto; height: 120px';
        box.innerHTML = '<p style="height: 600px; margin: 0">A bounded box</p>';
        feed.querySelector('[data-history-id="chat:15"]').after(box);
        feed.scrollTop += box.getBoundingClientRect().top - 200;
        return feed.scrollTop;
    }""")
    measured = {'newer': page.evaluate(BOX_PLACE, {'box': 'end', 'feed': middle})}
    measured['newerMoves'] = page.evaluate(CANCELABLE_SWIPE, {'target': '#nested-box p', 'ys': [300, 280, 240]})
    measured['edge'] = page.evaluate(BOX_PLACE, {'box': 'end', 'feed': 'end'})
    measured['edgeMoves'] = page.evaluate(CANCELABLE_SWIPE, {'target': '#nested-box p', 'ys': [300, 280, 240]})
    measured['older'] = page.evaluate(BOX_PLACE, {'box': 'top', 'feed': middle})
    page.wait_for_timeout(150)
    measured['olderMoves'] = page.evaluate(CANCELABLE_SWIPE, {'target': '#nested-box p', 'ys': [200, 220, 260]})
    facts(f'keyboard-swipe-through-box-{shell_ui["engine"]}', measured)
    assert measured['newer']['boxRoom'] <= 1 and measured['newer']['feedRoom'] > 100, measured
    assert measured['newerMoves'] == [False, False], measured
    assert measured['edge']['boxRoom'] <= 1 and measured['edge']['feedRoom'] <= 1, measured
    assert measured['edgeMoves'] == [True, True], measured
    assert measured['older']['box'] == 0 and measured['older']['feed'] > 100, measured
    assert measured['olderMoves'] == [False, False], measured
    page.wait_for_function('id => document.activeElement !== document.getElementById(id)', arg=field_id)
    assert field.input_value() == 'Keep my draft.'


FIND_GEOMETRY = """scope => {
    const room = document.querySelector(scope), sheet = room.querySelector('.chat-find');
    const bar = room.classList.contains('chat-instance-panel')
        ? room.closest('.project-panel').querySelector('.project-panel-bar')
        : room.querySelector('.chat-page-header');
    const box = el => el.getBoundingClientRect(), p = box(room), s = box(sheet), h = box(bar);
    return {barHeight: h.height, barFlow: getComputedStyle(bar).position, gap: s.top - p.top,
        fromBar: s.top - h.bottom, sheetHeight: s.height,
        focused: document.activeElement === sheet.querySelector('input'),
        keyboard: document.body.classList.contains('keyboard-open')};
}"""


def keep_find_sheet(page, name, geometry, clip, tmp_path):
    """The keyboard-raised Find sheet as published diagnostics when a test owner names a destination: the frame and exact
    geometry this test also keeps as local evidence (the frame bounded by its clip, at CSS size), in a producer folder that
    `diagnostic_directory` keys by `tmp_path / name`, so each engine, room and height has its own. Evidence only: a failed
    export keeps the environment to inspect, says only its exception's class in public output (a message can carry a local
    path) and never rewrites the verdict."""
    if not os.environ.get('OUROBOROS_TEST_EVIDENCE_ROOT'):
        return
    from ouroboros.test_evidence import diagnostic_directory, diagnostics_incomplete, report_diagnostic
    try:
        folder = diagnostic_directory(tmp_path / name, 'find-sheet-keyboard', publish=True)
        (folder / f'{name}.json').write_text(json.dumps(geometry, indent=1, sort_keys=True), encoding='utf-8')
        page.screenshot(path=str(folder / f'{name}.png'), clip=clip, scale='css')
    except Exception as exc:
        reason = type(exc).__name__
        report_diagnostic(f'TEST_DIAGNOSTICS_INCOMPLETE {name}: {reason}')
        diagnostics_incomplete(reason)


@pytest.mark.parametrize('height', [508, 250])
@pytest.mark.parametrize('room', ['main', 'project', 'telegram-project'])
def test_the_find_sheet_stays_a_step_under_the_rooms_bar_with_the_keyboard_up(shell_ui, room, height, tmp_path):
    fullscreen = room == 'telegram-project'
    page = telegram_phone(shell_ui, fullscreen=True) if fullscreen else phone(shell_ui, telegram=False)
    page.route('**/api/chat/history**', lambda route: route.fulfill(json=history([LONG_LINE] * 12)))
    page.goto(shell_ui['url'])
    if fullscreen:
        page.wait_for_function("document.documentElement.hasAttribute('data-telegram-fullscreen')")
    page.locator('#chat-messages[data-history-hydrated="true"]').wait_for()
    scope = '#page-chat'
    if room != 'main':
        open_project(page)
        scope = '.project-panel .chat-instance-panel'
    feed = page.locator('#chat-messages' if room == 'main' else f'{scope} .chat-messages')
    feed.click(position={'x': 40, 'y': 200})
    page.keyboard.press('ControlOrMeta+f')
    page.wait_for_function("s => document.querySelector(s + ' .chat-find input') === document.activeElement", arg=scope)
    still(page)
    rested = page.evaluate(FIND_GEOMETRY, scope)
    page.evaluate(f'window.__viewport({height})')  # the page's own keyboard detection, not a class the test adds
    page.wait_for_function("document.body.classList.contains('keyboard-open')")
    still(page)
    raised = page.evaluate(FIND_GEOMETRY, scope)
    name = f'find-sheet-keyboard-{height}-{room}-{shell_ui["engine"]}'
    facts(name, {'rested': rested, 'raised': raised})
    shot(page, name, {'x': 0, 'y': 0, 'width': 390, 'height': height})
    keep_find_sheet(page, name, {'rested': rested, 'raised': raised},
                    {'x': 0, 'y': 0, 'width': 390, 'height': height}, tmp_path)
    assert rested['focused'] and not rested['keyboard'] and rested['sheetHeight'] > 0, rested
    assert raised['focused'] and raised['keyboard'] and raised['sheetHeight'] > 0, raised
    assert 0 <= rested['fromBar'] <= 16, ('rested: the sheet floats a step under the floating bar', rested)
    # Typing keeps the room's reading construction in every host (owner 27.11, the keyboard's variant A): the bar still
    # floats and Find keeps its step under it, never a full bar of extra gap (the #3653 bug); the short viewport can
    # shrink the bar itself, so the step is read from its lower edge.
    assert raised['barFlow'] == 'absolute', raised
    assert abs(raised['fromBar'] - rested['fromBar']) <= 1, (rested, raised)


# The typing room as it stands (read, never scrolled): its bar and composer, the feed they float over, the composer's edge.
TYPING_ROOM = """id => {
    const field = document.getElementById(id), area = field.closest('#chat-input-area, .chat-input-area');
    const room = field.closest('.project-panel') || document.getElementById('page-chat');
    const bar = room.querySelector('.project-panel-bar, .chat-page-header');
    const feed = (field.closest('.chat-instance-panel') || room).querySelector('#chat-messages, .chat-messages');
    const box = (el) => el.getBoundingClientRect();
    const rows = [...feed.querySelectorAll('.chat-bubble')].filter((el) => el.getClientRects().length);
    return {keyboard: document.body.classList.contains('keyboard-open'), bar: getComputedStyle(bar).position,
        area: getComputedStyle(area).position, roomTop: box(room).top, feedTop: box(feed).top, barBottom: box(bar).bottom,
        areaTop: box(area).top, newest: box(rows.at(-1)).bottom, staged: area.querySelectorAll('.attach-badge').length,
        edges: [...area.querySelectorAll(':scope > .room-edge')].filter((el) => getComputedStyle(el).display !== 'none').map((el) => el.dataset.edge),
        dark: document.documentElement.dataset.theme !== 'light',
        lines: field.value.split('\\n').length};
}"""


@pytest.mark.parametrize('project_room', [False, True], ids=['main', 'project'])
def test_typing_keeps_the_floating_room_with_a_staged_file_and_a_long_draft(shell_ui, project_room):
    """An open keyboard makes the room shorter and changes nothing else (owner 27.11, the keyboard's variant A): the bar
    and the composer still float over the feed, which runs to the room's top under the bar, the composer keeps its edge,
    and the newest message rests just above the composer while it holds a staged file and a draft of three lines. The
    room starts at its newest message and is read as it stands, so a reader left behind by the change shows (review A3)."""
    page, field, field_id = loaded_browser_room(shell_ui, project_room, [LONG_LINE] * 12)
    scope = '#project-panel' if project_room else '#page-chat'
    page.locator(f'{scope} input[type=file]').first.set_input_files(
        {'name': 'notes.txt', 'mimeType': 'text/plain', 'buffer': b'Notes for the draft.'})
    field.fill('A draft\nwith a second line\nand a third')
    field.focus()
    page.evaluate('window.__viewport(508)')
    page.wait_for_function("document.body.classList.contains('keyboard-open')")
    still(page)
    typing = page.evaluate(TYPING_ROOM, field_id)
    name = f'typing-floating-room-{"project" if project_room else "main"}-{shell_ui["engine"]}'
    facts(name, typing)
    shot(page, name, {'x': 0, 'y': 0, 'width': 390, 'height': 508})
    assert typing['keyboard'] and typing['staged'] == 1 and typing['lines'] == 3, typing
    assert typing['bar'] == 'absolute' and typing['area'] == 'absolute', ('both still float', typing)
    assert typing['feedTop'] <= typing['roomTop'] + 1 < typing['barBottom'], ('the feed runs under the bar', typing)
    assert typing['edges'] == (['tint'] if typing['dark'] else ['soft', 'deep', 'tint']), ('the composer keeps its edge', typing)
    assert abs(typing['newest'] - typing['areaTop']) <= 1.5, ('the newest message rests just above the composer', typing)


def stage_reply(page, field_id):
    """The newest message's Reply stages its quote as the field's first line (at rest once its opening has run)."""
    page.locator('#' + field_id.replace('input', 'messages')).locator('.chat-message-reply').last.evaluate('b => b.click()')
    page.wait_for_function("""id => { const q = document.getElementById(id.replace(/input$/, 'input-area'))
        .querySelector('.chat-quote--composer'); return Boolean(q) && !q.matches('[data-motion], [data-hold]'); }""",
                           arg=field_id)


STAGED_NAME = 'project-design-review-attachment-{}.txt'
# A finger scrolling the composer until a staged × lies in the middle of what it sees: each scroller around it from the
# inside out (the strip; the composer, where staged files and a reply scroll together), whose sight ends above a field
# line anchored over its foot. The scroller stops at its ends.
REVEAL = """button => {
    const area = button.closest('.chat-input-area, #chat-input-area');
    for (let el = button.parentElement; el && el !== area; el = el.parentElement) {
        const style = getComputedStyle(el), r = button.getBoundingClientRect(), view = el.getBoundingClientRect();
        const line = el.querySelector(':scope > .chat-field > .chat-text-row');
        const bottom = line && getComputedStyle(line).position === 'sticky'
            ? Math.min(view.bottom, line.getBoundingClientRect().top) : view.bottom;
        if (/auto|scroll/.test(style.overflowX)) el.scrollLeft += (r.left + r.right - view.left - view.right) / 2;
        if (/auto|scroll/.test(style.overflowY)) el.scrollTop += (r.top + r.bottom - view.top - bottom) / 2;
    } }"""
# A typing composer's staged content as a finger meets it: where the composer stands against the bar, every file's × and
# a staged reply's cancel once scrolled into sight (whole: inside every box that clips it, and its centre and each side
# answer a press as itself, so nothing lies over it), what each staged row and the sight above the field line measure,
# and whether Send and the newest message's footer actions take their press.
STAGED = """id => {
    const area = document.getElementById(id.replace(/input$/, 'input-area')), strip = area.querySelector('.chat-attachment-preview');
    const wrap = area.querySelector('.chat-input-wrap'), line = area.querySelector('.chat-text-row');
    const quote = area.querySelector('.chat-quote--composer'), cancel = quote?.querySelector('.chat-quote-cancel');
    const room = area.closest('.project-panel') || document.getElementById('page-chat');
    const feed = document.getElementById(id.replace(/input$/, 'messages'));
    const newest = [...feed.querySelectorAll('.chat-bubble')].filter(el => el.getClientRects().length).at(-1);
    const footer = newest ? [...newest.querySelectorAll('button')].filter(el => el.getClientRects().length) : [];
    const bar = room.querySelector('.chat-page-header, .project-panel-bar'), send = area.querySelector('.chat-send-inline');
    const box = el => el.getBoundingClientRect();
    const answers = (el, x, y) => { const hit = y < visualViewport.height ? document.elementFromPoint(x, y) : null;
        return Boolean(hit && el.contains(hit)); };
    const reached = el => { const r = box(el); return answers(el, (r.left + r.right) / 2, (r.top + r.bottom) / 2); };
    const clips = el => { const out = [];
        for (let a = el.parentElement; a && a !== document.documentElement; a = a.parentElement) {
            const s = getComputedStyle(a);
            if (s.overflowX !== 'visible' || s.overflowY !== 'visible') out.push(a);
        }
        return out; };
    const sight = el => {
        (""" + REVEAL + """)(el);
        const r = box(el), x = (r.left + r.right) / 2, y = (r.top + r.bottom) / 2;
        const inside = clips(el).every(a => { const v = box(a);
            return r.left >= v.left - 0.5 && r.right <= v.right + 0.5 && r.top >= v.top - 0.5 && r.bottom <= v.bottom + 0.5; });
        const sides = [[x, r.top + 2], [x, r.bottom - 2], [r.left + 2, y], [r.right - 2, y]].every(([px, py]) => answers(el, px, py));
        return {whole: inside && sides, reached: reached(el)};
    };
    const scrolls = [strip, wrap].map(el => [el.scrollLeft, el.scrollTop]);
    const removes = [...strip.querySelectorAll('.attach-remove')].map(sight);
    const cancelled = cancel ? sight(cancel) : null;
    [strip, wrap].forEach((el, n) => { [el.scrollLeft, el.scrollTop] = scrolls[n]; });
    const rows = new Set([...strip.querySelectorAll('.attach-badge')].map(b => Math.round(box(b).top))).size;
    const height = el => (el ? Math.round(box(el).height * 10) / 10 : null), style = getComputedStyle(area);
    return {barBottom: box(bar).bottom, areaTop: box(area).top, viewport: visualViewport.height, rows, removes,
            cancel: cancelled, sight: Math.round((box(line).top - box(wrap).top) * 10) / 10,
            short: Boolean(area.closest('[data-short-room]')), send: reached(send), sendBottom: box(send).bottom,
            kind: area.closest('[data-short-room]')?.getAttribute('data-short-room') ?? null,
            footer: footer.map(reached),
            keyboard: document.body.classList.contains('keyboard-open'),
            parts: {area: height(area), pad: [style.paddingTop, style.paddingBottom], strip: height(strip),
                    badge: height(strip.querySelector('.attach-badge')), row: height(area.querySelector('.chat-toolbar-row')),
                    field: height(area.querySelector('.chat-field')), quote: height(quote), line: height(line),
                    wrapGap: getComputedStyle(wrap).rowGap}};
}"""


# A typing composer holding a staged reply, as a finger meets it (reviews R2, R4): whether it scrolls, and with ↓ and Back
# to reading shown as reading back shows them, whether each takes a press at its centre (nothing over it) and still
# answers beneath whatever covers it (clipped, nothing answers there), how far above the composer it stands and how
# far in from the composer's end (↓) or start (Back to reading) as the files' strip spans it; then,
# scrolled to its other end (the files above in sight), whether it scrolled, how far ☰'s centre lies from "+"'s and
# whether ☰ takes its press, and whether the field line kept its place at the composer's foot.
ANCHORED = """id => {
    const area = document.getElementById(id.replace(/input$/, 'input-area'));
    const wrap = area.querySelector('.chat-input-wrap'), menu = area.querySelector('.composer-menu');
    const plus = area.querySelector('.chat-plus-btn'), down = area.querySelector('.chat-scroll-bottom-btn');
    const line = area.querySelector('.chat-text-row');
    const box = el => el.getBoundingClientRect(), at = wrap.scrollTop;
    const centre = r => [(r.left + r.right) / 2, (r.top + r.bottom) / 2];
    const own = el => el.contains(document.elementFromPoint(...centre(box(el))));
    const under = el => document.elementsFromPoint(...centre(box(el))).some(n => el.contains(n));
    let back = wrap.querySelector(':scope > .rw-back'), made = !back;
    if (made) { back = document.createElement('button'); back.className = 'rw-back'; back.textContent = 'Back to reading';
        wrap.append(back); }
    const hidden = back.hidden;
    back.hidden = false;
    down.classList.add('visible');
    const w = box(wrap), before = box(line), a = box(area), d = box(down), b = box(back), s = box(area.querySelector('.chat-attachment-preview'));
    const room = area.closest('.project-panel') || document.getElementById('page-chat');
    const shown = el => getComputedStyle(el).visibility !== 'hidden';
    const out = {scrolls: wrap.scrollHeight - wrap.clientHeight > 1, scroller: getComputedStyle(wrap).overflowY,
        barBottom: box(room.querySelector('.chat-page-header, .project-panel-bar')).bottom,
        downTop: d.top, backTop: b.top, downShown: shown(down), backShown: shown(back),
        backReal: !made, downClear: own(down), downUnder: under(down), downAbove: w.top - d.bottom,
        backClear: own(back), backUnder: under(back), backAbove: w.top - b.bottom,
        downEnd: s.right - d.right, backStart: b.left - s.left,
        lineFoot: a.bottom - before.bottom};
    wrap.scrollTop = -wrap.scrollHeight;
    const m = box(menu), p = box(plus), after = box(line);
    Object.assign(out, {scrolled: wrap.scrollTop !== at, menu: Math.abs(m.top + m.bottom - p.top - p.bottom) / 2,
        menuReached: own(menu), lineMoved: Math.abs(after.bottom - before.bottom) + Math.abs(after.top - before.top)});
    down.classList.remove('visible');
    if (made) back.remove(); else back.hidden = hidden;
    wrap.scrollTop = at;
    return out;
}"""


# (width, height, visible px, the room's short kind: '' short by height, 'staged' short for its staged reply and files,
# None not short; a staged reply)
@pytest.mark.parametrize('size', [(667, 375, 180, '', False), (667, 375, 180, '', True), (375, 667, 240, 'staged', True),
                                  (375, 667, 295, None, False), (375, 667, 295, 'staged', True),
                                  (390, 844, 420, None, True), (390, 844, 508, None, False), (390, 844, 508, None, True)],
                         ids=['landscape-180', 'landscape-180-reply', 'portrait-240-reply', 'portrait-295',
                              'portrait-295-reply', 'portrait-420-reply', 'portrait-508', 'portrait-508-reply'])
@pytest.mark.parametrize('project_room', [False, True], ids=['main', 'project'])
def test_a_staged_files_remove_stays_in_reach_while_typing_in_a_short_room(shell_ui, project_room, size):
    """While typing the composer never grows under the room's bar and its staged files give way before the feed's 60px
    (owner 27.11, the keyboard's variant A; review A1). In a short room they lie in one row that scrolls sideways; in a
    room that is not short their strip keeps to what the bar, the unfolded composer and those 60px leave, so the newest
    message's foot and its actions rest in the clear band (295 px), and a tall room keeps its rows (508 px, the passing
    control). In each, every × is whole and in reach, Send anchored and every control in reach, and a tap at the second
    ×'s centre removes that file. Four real files with long names, a three-line draft, the page's own viewport handler.
    A 180 px room sheds feed last, as it sheds air and the capsule row first (DESIGN "The composer field"): there the
    feed keeps what the row of files and one field line leave, and the newest footer sits behind the bar's band, where a
    press reaches its actions only between the bar's controls. With a staged reply too (review R2) the files and the
    reply scroll together above the anchored field line: the row of files and the reply each fit whole in the sight
    above it, and every × and the reply's cancel come whole into that sight. A taller room that cannot hold the reply
    and the files with one field line and the feed's 60px is short for them (review R4: 240 and 295 px): its composer
    takes the short room's form and keeps those 60px, so ↓ and Back to reading take their press above it; a roomy room
    keeps its layout (with the reply at 420 px, where the field gives way to two lines first, and at 508 px)."""
    width, height, visible, kind, reply = size
    short = kind is not None
    page, field, field_id = loaded_browser_room(shell_ui, project_room, [LONG_LINE] * 12, width=width, height=height,
                                                addressed=reply)
    area = page.locator('#' + field_id.replace('input', 'input-area'))
    if reply:
        stage_reply(page, field_id)
    area.locator('input[type=file]').set_input_files(
        [{'name': STAGED_NAME.format(n), 'mimeType': 'text/plain', 'buffer': b'text'} for n in range(1, 5)])
    field.fill('A draft\nwith a second line\nand a third')
    field.focus()
    page.evaluate('h => window.__viewport(h)', visible)
    page.wait_for_function("document.body.classList.contains('keyboard-open')")
    still(page)
    staged, fit = page.evaluate(STAGED, field_id), page.evaluate(FIT, field_id)
    anchored = page.evaluate(ANCHORED, field_id) if reply else None
    name = (f'staged-remove-{width}x{visible}{"-reply" if reply else ""}-{"project" if project_room else "main"}'
            f'-{shell_ui["engine"]}')
    shot(page, name, {'x': 0, 'y': 0, 'width': width, 'height': visible})
    area.locator('.attach-remove').nth(1).evaluate(REVEAL)  # as a finger scrolls the composer to that file
    settle(page)
    second = area.locator('.attach-remove').nth(1).bounding_box()
    # A finger's tap at the × centre: only touch meets a keyboard room (a fine pointer never opens one).
    page.touchscreen.tap(second['x'] + second['width'] / 2, second['y'] + second['height'] / 2)
    remaining = area.locator('.attach-name').all_text_contents()
    facts(name, {'staged': staged, 'fit': fit, 'anchored': anchored, 'remaining': remaining})
    assert staged['keyboard'] and staged['kind'] == kind and len(staged['removes']) == 4, staged
    assert staged['areaTop'] >= staged['barBottom'] - 0.5, ('the composer never grows under the bar', staged)
    assert all(r['whole'] and r['reached'] for r in staged['removes']), ('every × whole and in reach', staged)
    if reply:  # the reply's cancel too, and each staged row fits whole in the sight above the field line (review R2)
        assert staged['cancel'] and staged['cancel']['whole'] and staged['cancel']['reached'], ('the cancel whole', staged)
        assert max(staged['parts']['strip'], staged['parts']['quote']) <= staged['sight'] + 0.5, ('a whole row', staged)
        # The field line stays at the composer's foot; where the composer scrolls, scrolled to the files ☰ stays on the
        # line beside "+"; ↓ and Back to reading stand above the composer, unclipped, and outside a room short by height
        # (whose composer reaches the bar) nothing lies over them (review R4); a roomy room has no scroll at all.
        assert anchored['lineFoot'] <= 8.5 and anchored['lineMoved'] <= 1, ('the field line pinned', anchored)
        assert not anchored['scrolls'] or (anchored['scrolled'] and anchored['menu'] <= 1 and anchored['menuReached']), (
            '☰ beside "+"', anchored)
        # Where their place lies in the bar's band (a room short by height whose composer reaches the bar), ↓ and Back to
        # reading are not shown, a press there meeting the bar's controls (review D1); elsewhere they stand above the
        # composer, unclipped, with nothing over them.
        if min(anchored['downTop'], anchored['backTop']) < anchored['barBottom'] - 0.5:
            assert not anchored['downShown'] and not anchored['backShown'], ('↓ and Back to reading not shown', anchored)
        else:
            assert anchored['downUnder'] and anchored['backUnder'] and min(anchored['downAbove'], anchored['backAbove']) >= 7, (
                '↓ and Back to reading above the composer, unclipped', anchored)
            assert anchored['downClear'] and anchored['backClear'], ('↓ and Back to reading clear', anchored)
        # They keep their place against the composer's top, as in any room: a step above it, ↓ a step in from its end,
        # Back to reading at its start (review R4).
        assert max(abs(anchored['downAbove'] - 8), abs(anchored['backAbove'] - 8), abs(anchored['downEnd'] - 8),
                   abs(anchored['backStart'])) <= 1, ("↓ and Back to reading in their place", anchored)
        assert short or anchored['scroller'] == 'visible', ('a roomy room keeps its layout', anchored)
    assert staged['rows'] == 1 if short else staged['rows'] >= 2, ('one sideways row in a short room only', staged)
    assert staged['send'] and staged['sendBottom'] <= staged['viewport'] + 0.5, ('Send anchored and in reach', staged)
    assert short or (staged['footer'] and all(staged['footer'])), ("the newest footer takes its presses", staged)
    assert not fit['unreached'] and fit['clearHeight'] >= 0, ('every control in reach, the feed above the composer', fit)
    assert fit['foot'] or short, ("the newest message's foot in the clear band", fit)
    # The file whose × took the tap is the one gone, not a neighbour (review R3).
    assert remaining == [STAGED_NAME.format(n) for n in (1, 3, 4)], ('the tap removed its own file', remaining)


# Where the field's caret stands: collapsed at the draft's end and its line inside the field's visible part (the
# bottom padding may lie below), the field's own scroll and the page's.
CARET_AT_END = """id => {
    const f = document.getElementById(id), pad = parseFloat(getComputedStyle(f).paddingBottom) || 0;
    return {focused: document.activeElement === f, at: f.selectionStart, length: f.value.length, top: f.scrollTop,
        shown: f.selectionStart === f.selectionEnd && f.scrollTop + f.clientHeight >= f.scrollHeight - pad - 1,
        scrollY: window.scrollY}; }"""


@pytest.mark.parametrize('reading', [False, True], ids=['following', 'reading-back'])
@pytest.mark.parametrize('project_room', [False, True], ids=['main', 'project'])
def test_a_reply_staged_while_typing_in_a_low_room_gives_it_the_short_form(shell_ui, project_room, reading):
    """A low room (375×667, 240 px visible) whose typing composer cannot hold its four staged files with a line and the
    feed's 60px is short for them (#4683; review R4), and a reply staged while the owner types keeps it so with nothing
    else moving: its composer has the short room's form (the capsule row folded, ☰ beside "+"), keeping the feed's 60px,
    every control in reach, every × and the reply's cancel whole in reach. Read back first, which puts the keyboard away
    until the Reply's focus brings it back (the visible height held at 240 px here, the room as short for the files at
    rest), the feed holds its place as the composer grows, so no scroll of the feed brings the fold: the room's word
    does. The focus Reply gives back shows the draft's caret line in the field, the page unmoved (#4636: WebKit reads no
    caret at that focus), and a read up the draft afterwards stays where the reader put it, also through Esc, which
    cancels the reply in the field that kept its focus (#4636) while the files keep the room short (#4683)."""
    page, field, field_id = loaded_browser_room(shell_ui, project_room, [LONG_LINE] * 24, width=375, height=667,
                                                addressed=True)
    area = page.locator('#' + field_id.replace('input', 'input-area'))
    area.locator('input[type=file]').set_input_files(
        [{'name': STAGED_NAME.format(n), 'mimeType': 'text/plain', 'buffer': b'text'} for n in range(1, 5)])
    field.fill('A draft\nwith a second line\nand a third')
    field.focus()
    page.evaluate('window.__viewport(240)')
    page.wait_for_function("document.body.classList.contains('keyboard-open')")
    still(page)
    if reading:  # the owner reads back a little (the keyboard goes away): the feed keeps its place from then on
        page.locator('#' + field_id.replace('input', 'messages')).evaluate(
            "f => { f.dispatchEvent(new WheelEvent('wheel', {deltaY: -600})); f.scrollTop -= 600; }")
        still(page)
    before = page.evaluate(STAGED, field_id)
    assert before['keyboard'] is not reading, ('reading back put the keyboard away', before)
    assert before['kind'] == ('rest' if reading else 'staged'), ('the files alone make it short', before)
    stage_reply(page, field_id)  # the reply's Reply (its press) gives the field its focus back, as nothing else does
    still(page)
    staged, fit = page.evaluate(STAGED, field_id), page.evaluate(FIT, field_id)
    caret = page.evaluate(CARET_AT_END, field_id)
    page.evaluate("id => { const f = document.getElementById(id); f.scrollTop = 0; f.dispatchEvent(new Event('scroll')); }",
                  field_id)  # the reader reads the draft's first line
    still(page)
    read = page.evaluate(CARET_AT_END, field_id)
    page.keyboard.press('Escape')  # in the draft, which kept its focus: the reply goes, the files stay
    still(page)
    cancelled, kept = page.evaluate(STAGED, field_id), page.evaluate(CARET_AT_END, field_id)
    name = (f'staged-reply-while-typing-240{"-reading" if reading else ""}-{"project" if project_room else "main"}'
            f'-{shell_ui["engine"]}')
    facts(name, {'before': before, 'staged': staged, 'fit': fit, 'caret': caret, 'read': read, 'cancelled': cancelled,
                 'kept': kept})
    shot(page, name, {'x': 0, 'y': 0, 'width': 375, 'height': 240})
    assert staged['kind'] == 'staged' and fit['folded'], ('short for the reply and files, the row folded', staged, fit)
    assert staged['areaTop'] >= staged['barBottom'] + 59.5, ("the composer keeps the feed's 60px", staged)
    assert all(r['whole'] and r['reached'] for r in staged['removes']), ('every × whole and in reach', staged)
    assert staged['cancel'] and staged['cancel']['whole'] and staged['cancel']['reached'], ('the cancel whole', staged)
    assert not fit['unreached'], ('every control in reach', fit)
    assert caret['focused'] and caret['at'] == caret['length'] and caret['shown'], ("the caret's line in sight", caret)
    assert caret['scrollY'] == 0 and read['top'] == 0, ('the page still, the read kept', caret, read)
    assert cancelled['cancel'] is None and cancelled['kind'] == 'staged', ('the reply gone, the room short', cancelled)
    assert kept['focused'] and kept['top'] == 0 and kept['scrollY'] == 0, ('Esc keeps the read and the page', kept)


# The composer a typing room gives its staged reply and files, as a finger meets it: whether the room is short for them,
# the capsules in sight, the field's height and the feed it leaves above the composer.
def staged_composer(page, field_id):
    staged, fit = page.evaluate(STAGED, field_id), page.evaluate(FIT, field_id)
    return {'kind': staged['kind'], 'capsules': fit['capsules'], 'field': fit['field'], 'feed': fit['clearHeight'],
            'focused': fit['focused'], 'files': len(staged['removes'])}


def same_composer(a, b):
    return (a['kind'], a['capsules']) == (b['kind'], b['capsules']) and abs(a['field'] - b['field']) <= 1 \
        and abs(a['feed'] - b['feed']) <= 1


def typing_with_reply_and_files(shell_ui, project_room, names, *, width, visible):
    page, field, field_id = loaded_browser_room(shell_ui, project_room, [LONG_LINE] * 12, width=width, height=844,
                                                addressed=True)
    area = page.locator('#' + field_id.replace('input', 'input-area'))
    stage_reply(page, field_id)
    area.locator('input[type=file]').set_input_files(
        [{'name': name, 'mimeType': 'text/plain', 'buffer': b'text'} for name in names])
    field.fill('A draft\nwith a second line\nand a third')
    field.focus()
    page.evaluate('h => window.__viewport(h)', visible)
    page.wait_for_function("document.body.classList.contains('keyboard-open')")
    still(page)
    return page, area, field_id


@pytest.mark.parametrize('project_room', [False, True], ids=['main', 'project'])
def test_a_widened_typing_room_asks_again_whether_its_staged_files_fit(shell_ui, project_room):
    """A typing room short for a staged reply and files (review R4) asks again when its composer widens, as a split
    screen widened while the owner types (review R5): at the same final size, widening alone and widening through a
    taller room end in the same composer (its capsules, its field's height, the feed it leaves), the ordinary one where
    the files now lie in a row, while a room still too narrow for them stays compact. 375 px wide and 375 px visible,
    then 400 and 640 px wide; a reply, four short file names and a three-line draft."""
    page, area, field_id = typing_with_reply_and_files(shell_ui, project_room, [f'file-{n}.txt' for n in range(1, 5)],
                                                       width=375, visible=375)
    narrow = staged_composer(page, field_id)
    page.set_viewport_size({'width': 400, 'height': 844})
    still(page)
    nearly = staged_composer(page, field_id)
    page.set_viewport_size({'width': 640, 'height': 844})
    still(page)
    widened = staged_composer(page, field_id)
    for visible in (420, 375):  # the same size reached through a taller room
        page.evaluate('h => window.__viewport(h)', visible)
        still(page)
    through = staged_composer(page, field_id)
    name = f'staged-widen-{"project" if project_room else "main"}-{shell_ui["engine"]}'
    facts(name, {'narrow': narrow, 'nearly': nearly, 'widened': widened, 'through': through})
    shot(page, name, {'x': 0, 'y': 0, 'width': 640, 'height': 375})
    assert narrow['kind'] == 'staged' and narrow['capsules'] == 0, ('the narrow room compact', narrow)
    assert nearly['kind'] == 'staged' and nearly['capsules'] == 0, ('400 px still too narrow: compact', nearly)
    assert same_composer(widened, through), ('both routes to 640 px end in one composer', widened, through)
    assert widened['kind'] is None and widened['capsules'] > 0 and widened['feed'] >= 59.5, (
        'the ordinary composer where the files fit', widened)


@pytest.mark.parametrize('project_room', [False, True], ids=['main', 'project'])
def test_staged_files_removed_with_the_field_focused_let_the_rest_take_the_ordinary_composer(shell_ui, project_room):
    """A typing room short for a staged reply and files (review R4) asks again when files are removed while the field
    keeps its focus (review R6): at 390×844 with 385 px visible, a reply, four long file names and a three-line draft,
    the room stays compact while what is left still cannot lie in the ordinary composer, and once one file is left it
    takes the ordinary composer, the same one the room shows when it reaches that size afresh. Each × takes a finger's
    tap, and the field keeps its focus through it, so a phone keeps its keyboard (#4650)."""
    names = [STAGED_NAME.format(n) for n in range(1, 5)]
    page, area, field_id = typing_with_reply_and_files(shell_ui, project_room, names, width=390, visible=385)
    steps = [staged_composer(page, field_id)]
    for _ in range(3):  # each × tapped at its centre once a finger scrolls it into sight
        remove = area.locator('.attach-remove').last
        remove.evaluate(REVEAL)
        settle(page)
        box = remove.bounding_box()
        page.touchscreen.tap(box['x'] + box['width'] / 2, box['y'] + box['height'] / 2)
        still(page)
        steps.append(staged_composer(page, field_id))
    for visible in (420, 385):  # the same room and content reached afresh
        page.evaluate('h => window.__viewport(h)', visible)
        still(page)
    fresh = staged_composer(page, field_id)
    name = f'staged-removed-{"project" if project_room else "main"}-{shell_ui["engine"]}'
    facts(name, {'steps': steps, 'fresh': fresh})
    assert [s['files'] for s in steps] == [4, 3, 2, 1] and all(s['focused'] for s in steps), ('focus kept', steps)
    assert all(s['kind'] == 'staged' and s['capsules'] == 0 for s in steps[:3]), ('compact while they overfill', steps)
    assert steps[3]['kind'] is None and steps[3]['capsules'] > 0, ('one file left: the ordinary composer', steps)
    assert same_composer(steps[3], fresh), ('the composer a fresh room of that size shows', steps[3], fresh)


# The field's failed-Send line as the room shows it: its words, tone and role, whether it is on the screen the room reads
# and takes a press at its middle, whether the field names it as its description, the notices the page shows, and the
# field's focus, draft and staged files.
SEND_FAILURE = """id => {
    const area = document.getElementById(id.replace(/input$/, 'input-area')), field = document.getElementById(id);
    const line = area.querySelector('.chat-send-failure'), r = line.getBoundingClientRect();
    const hit = r.height > 0 ? document.elementFromPoint((r.left + r.right) / 2, (r.top + r.bottom) / 2) : null;
    return {said: line.textContent, tone: line.dataset.tone || null, role: line.getAttribute('role'),
        shown: r.height > 0 && r.top >= 0 && r.bottom <= visualViewport.height + 0.5 && Boolean(hit && line.contains(hit)),
        described: (field.getAttribute('aria-describedby') || '').split(/\\s+/).includes(line.id),
        notices: [...document.querySelectorAll('.toast:not(.is-hiding)')].map(n => n.textContent.trim()),
        focused: document.activeElement === field, draft: field.value, files: area.querySelectorAll('.attach-badge').length,
        keyboard: document.body.classList.contains('keyboard-open')};
}"""


@pytest.mark.parametrize('project_room', [False, True], ids=['main', 'project'])
def test_a_send_that_fails_with_the_keyboard_up_says_why_on_the_fields_line(shell_ui, project_room):
    """A phone typing in a low room (375×667, 240 px visible) with a staged file presses Send (its keyboard's Enter)
    and the upload fails: the server answers 500, disk full (#4796: a notice could find no room above the typing
    composer). The field says why on its own line above its text row, as its state and its description, in the
    error's tone; the words and the file stay for Send to try again, the field keeps its focus and the keyboard stays
    up, and no notice says it a second time (DESIGN "Status and chips": an action failed and can be tried again). An
    edit clears the line; Send failing again says it again."""
    page, field, field_id = loaded_browser_room(shell_ui, project_room, [LONG_LINE] * 12, width=375, height=667,
                                                scripts=(_CAPTURE_TEST_SOCKET,))
    page.wait_for_function("() => window.__testSockets?.some(s => s.readyState === 1)")
    area = page.locator('#' + field_id.replace('input', 'input-area'))
    area.locator('input[type=file]').set_input_files([{'name': 'notes.txt', 'mimeType': 'text/plain', 'buffer': b'text'}])
    draft = 'A draft that goes with its file'
    field.fill(draft)
    field.focus()
    page.evaluate('window.__viewport(240)')
    page.wait_for_function("document.body.classList.contains('keyboard-open')")
    still(page)
    page.route('**/api/chat/upload', lambda route: route.fulfill(
        status=500, content_type='application/json', body=json.dumps({'ok': False, 'error': 'disk full'}))
        if route.request.method == 'POST' else route.continue_())
    said = "id => document.getElementById(id.replace(/input$/, 'input-area')).querySelector('.chat-send-failure').textContent"
    page.keyboard.press('Enter')
    page.wait_for_function(f"id => ({said})(id) === 'Upload error: disk full'", arg=field_id, timeout=15_000)
    still(page)
    failed = page.evaluate(SEND_FAILURE, field_id)
    page.keyboard.type('!')
    edited = page.evaluate(SEND_FAILURE, field_id)
    page.keyboard.press('Enter')
    page.wait_for_function(f"id => ({said})(id) === 'Upload error: disk full'", arg=field_id, timeout=15_000)
    again = page.evaluate(SEND_FAILURE, field_id)
    name = f'send-failure-240-{"project" if project_room else "main"}-{shell_ui["engine"]}'
    facts(name, {'failed': failed, 'edited': edited, 'again': again})
    shot(page, name, {'x': 0, 'y': 0, 'width': 375, 'height': 240})
    assert failed['tone'] == 'danger' and failed['role'] == 'alert', ("the line in the error's tone, said aloud", failed)
    assert failed['shown'] and failed['described'], ('on the screen the room reads, the field described by it', failed)
    assert not any('Upload error' in notice for notice in failed['notices']), ('no notice says it again', failed)
    assert failed['focused'] and failed['keyboard'], ('the field keeps its focus, the keyboard stays up', failed)
    assert failed['draft'] == draft and failed['files'] == 1, ('the words and the file stay for Send', failed)
    assert edited['said'] == '' and not edited['described'] and edited['draft'] == draft + '!', ('an edit clears it', edited)
    assert again['described'] and again['files'] == 1 and again['draft'] == draft + '!', ('Send tried again: said again', again)


# A failed Send's words that no short room shows at once (#4796): a saved file's name of 184 letters without a space in
# the sentence the composer gives it, and a further sentence.
LONG_FAILURE = ('Saved attachment “' + 'W' * 184 + '.txt” is unavailable: the copy kept with this draft could not be '
                'read. Remove it or attach it again, then press Send.')
# The failed-Send line as a finger scrolls it from its start, half its height at a time: how many of its letters never
# came into its sight (a letter's middle answering a press as the line, above the keyboard), its offset as found and
# its height in lines, and whether the field takes a press at its middle.
READ_FAILURE = """id => {
    const area = document.getElementById(id.replace(/input$/, 'input-area')), field = document.getElementById(id);
    const line = area.querySelector('.chat-send-failure'), words = line.firstChild, range = document.createRange();
    const answers = (el, r) => r.width > 0 && (r.top + r.bottom) / 2 < visualViewport.height
        && el.contains(document.elementFromPoint((r.left + r.right) / 2, (r.top + r.bottom) / 2));
    const at = line.scrollTop, seen = new Set();
    for (let top = 0; top <= line.scrollHeight; top += Math.max(1, line.clientHeight / 2)) {
        line.scrollTop = top;
        for (let i = 0; i < words.length; i++) {
            if (seen.has(i) || /\\s/.test(words.data[i])) continue;
            range.setStart(words, i);
            range.setEnd(words, i + 1);
            if (answers(line, range.getBoundingClientRect())) seen.add(i);
        }
    }
    line.scrollTop = at;
    return {at, unread: words.data.replace(/\\s/g, '').length - seen.size,
        lines: Math.round(line.clientHeight / parseFloat(getComputedStyle(line).lineHeight)),
        field: answers(field, field.getBoundingClientRect())};
}"""
# A finger moving up over that line as the page's own handlers meet it: whether the keyboard's boundary lock cancels the
# move (a cancelable synthetic touch, which no browser scrolls for).
LINE_MOVE = """line => {
    const r = line.getBoundingClientRect(), x = (r.left + r.right) / 2, y = (r.top + r.bottom) / 2;
    let cancelled = null;
    for (const [type, dy] of [['touchstart', 0], ['touchmove', -40]]) {
        const event = new Event(type, {bubbles: true, cancelable: true});
        const touch = {identifier: 1, clientX: x, clientY: y + dy, target: line};
        Object.defineProperty(event, 'touches', {value: [touch]});
        Object.defineProperty(event, 'changedTouches', {value: [touch]});
        line.dispatchEvent(event);
        cancelled = event.defaultPrevented;
    }
    return cancelled;
}"""


@pytest.mark.parametrize('room', [(240, False, False, 'staged'), (180, True, True, '')],
                         ids=['main-files-240', 'project-reply-180'])
def test_a_long_failed_send_reads_whole_in_its_line_and_keeps_the_field_and_files_in_reach(shell_ui, room):
    """A phone typing in a low room (375×667: 240 px visible with two staged files in Main, 180 px with a reply too in
    a Project) presses Send, and the upload fails with words no such room shows at once (#4796): a file's name without
    a space inside a sentence. The field's line wraps every word, the name too, and keeps to one line there, scrolling
    the rest inside it: every letter comes into its sight as it scrolls, a finger's move over it is its own scroll (the
    keyboard's boundary lock lets it through; Chromium drives a trusted drag), and Send failing again shows the words
    from their start. The field's line and Send stay above the keyboard, the room as short as before with every staged
    × whole and in reach, and a tap on one removes its file and clears the line, the field keeping its focus."""
    visible, project_room, reply, kind = room
    page, field, field_id = loaded_browser_room(shell_ui, project_room, [LONG_LINE] * 12, width=375, height=667,
                                                addressed=reply, scripts=(_CAPTURE_TEST_SOCKET,))
    page.wait_for_function("() => window.__testSockets?.some(s => s.readyState === 1)")
    area = page.locator('#' + field_id.replace('input', 'input-area'))
    line = area.locator('.chat-send-failure')
    if reply:
        stage_reply(page, field_id)
    area.locator('input[type=file]').set_input_files(
        [{'name': STAGED_NAME.format(n), 'mimeType': 'text/plain', 'buffer': b'text'} for n in (1, 2)])
    draft = 'A draft that goes with its files'
    field.fill(draft)
    field.focus()
    page.evaluate('h => window.__viewport(h)', visible)
    page.wait_for_function("document.body.classList.contains('keyboard-open')")
    still(page)
    page.route('**/api/chat/upload', lambda route: route.fulfill(
        status=500, content_type='application/json', body=json.dumps({'ok': False, 'error': LONG_FAILURE}))
        if route.request.method == 'POST' else route.continue_())
    said = 'Upload error: ' + LONG_FAILURE
    says = ("([id, said]) => document.getElementById(id.replace(/input$/, 'input-area'))"
            ".querySelector('.chat-send-failure').textContent === said")
    page.keyboard.press('Enter')
    page.wait_for_function(says, arg=[field_id, said], timeout=15_000)
    still(page)
    name = f'send-failure-long-{"project" if project_room else "main"}-{visible}-{shell_ui["engine"]}'
    shot(page, name, {'x': 0, 'y': 0, 'width': 375, 'height': visible})
    failed, read, staged = (page.evaluate(script, field_id) for script in (SEND_FAILURE, READ_FAILURE, STAGED))
    locked, moved = line.evaluate(LINE_MOVE), None
    if shell_ui['engine'] == 'chromium':  # a finger's drag up over the line (WebKit drives no trusted drag here)
        box = line.bounding_box()
        x, y = box['x'] + box['width'] / 2, box['y'] + box['height'] / 2
        touch_drag(page, (x, y), (x, y - 60))
        still(page)
        moved = line.evaluate('(el, id) => ({top: el.scrollTop, focused: document.activeElement?.id === id})', field_id)
    end = line.evaluate('el => { el.scrollTop = el.scrollHeight; return el.scrollTop; }')
    with page.expect_request(lambda request: request.method == 'POST' and '/api/chat/upload' in request.url):
        page.keyboard.press('Enter')  # Send fails again while the line rests at its end
    page.wait_for_function(says, arg=[field_id, said], timeout=15_000)
    still(page)
    again = page.evaluate(READ_FAILURE, field_id)
    remove = area.locator('.attach-remove').first
    remove.evaluate(REVEAL)
    settle(page)
    box = remove.bounding_box()
    page.touchscreen.tap(box['x'] + box['width'] / 2, box['y'] + box['height'] / 2)
    still(page)
    left, remaining = page.evaluate(SEND_FAILURE, field_id), area.locator('.attach-name').all_text_contents()
    facts(name, {'failed': failed, 'read': read, 'staged': staged, 'locked': locked, 'moved': moved, 'end': end,
                 'again': again, 'left': left, 'remaining': remaining})
    assert failed['said'] == said and failed['tone'] == 'danger' and failed['role'] == 'alert', ('said whole', failed)
    assert failed['shown'] and failed['described'], ('on the screen the room reads, the field described by it', failed)
    assert not any('Upload error' in notice for notice in failed['notices']), ('no notice says it again', failed)
    assert failed['focused'] and failed['keyboard'] and failed['draft'] == draft and failed['files'] == 2, (
        'the focus, the keyboard, the words and the files stay for Send', failed)
    assert read['at'] == 0 and read['lines'] == 1 and read['unread'] == 0, ('every letter read in its one line', read)
    assert read['field'] and staged['send'] and staged['sendBottom'] <= staged['viewport'] + 0.5, (
        "the field's line and Send above the keyboard", read, staged)
    assert staged['kind'] == kind and staged['areaTop'] >= staged['barBottom'] + (59.5 if kind else -0.5), (
        'the room as short as before, with the feed it keeps', staged)
    assert all(r['whole'] and r['reached'] for r in staged['removes']), ('every × whole and in reach', staged)
    assert locked is False and (moved is None or (moved['top'] > 0 and moved['focused'])), (
        "a finger's move over the line scrolls it, the field keeping its focus", locked, moved)
    assert end > 0 and again['at'] == 0 and again['unread'] == 0, (
        'Send failing again reads from its start', end, again)
    assert remaining == [STAGED_NAME.format(2)] and left['said'] == '' and left['focused'] and left['keyboard'], (
        'a tap on its × removes the file and clears the line, the keyboard up', remaining, left)


# The failed-Send line as a keyboard meets it: the words it says, whether it is a stop of its own, its role and any
# label over its words, whether they overflow it and how far is left to scroll, its focus ring, whether the field
# names it, where the focus is, and whether the keyboard is up.
LINE_KEYS = """id => {
    const area = document.getElementById(id.replace(/input$/, 'input-area')), field = document.getElementById(id);
    const line = area.querySelector('.chat-send-failure'), focused = document.activeElement;
    const travel = line.scrollHeight - line.clientHeight;
    return {said: line.textContent, stop: line.getAttribute('tabindex'), role: line.getAttribute('role'),
        name: line.getAttribute('aria-label'), overflows: line.clientHeight > 0 && travel > 1,
        left: travel - line.scrollTop, ring: line.matches(':focus-visible'),
        described: (field.getAttribute('aria-describedby') || '').split(/\\s+/).includes(line.id),
        focus: focused === field ? 'field' : focused === line ? 'line' : focused?.id || null,
        keyboard: document.body.classList.contains('keyboard-open')};
}"""


def test_a_failed_sends_line_is_a_keyboard_stop_exactly_while_it_overflows(shell_ui):
    """A 375×667 room typed in from a hardware keyboard, no on-screen one up, presses Send with two staged files and
    the upload fails with words past the field's three lines (#4796). WebKit gives a scrolling box no keyboard entry,
    so the line is a stop exactly while its words overflow it (scroll_fade.js `stop`), still the field's alert and
    description with no label over its words: Shift+Tab from the field reaches it with its ring and its keys scroll it
    to its last word, while nothing moves the focus by itself. A desk's width that shows the words whole and words that
    fit leave it no stop; a phone's keyboard rising over a short room, whose one line the same words overflow, makes it
    one until the keyboard goes down, and a tap on it there leaves the field its focus and the keyboard up. An edit
    clears it, its stop with it."""
    page, field, field_id = loaded_browser_room(shell_ui, False, [LONG_LINE] * 12, width=375, height=667,
                                                scripts=(_CAPTURE_TEST_SOCKET,))
    page.wait_for_function("() => window.__testSockets?.some(s => s.readyState === 1)")
    area = page.locator('#' + field_id.replace('input', 'input-area'))
    line = area.locator('.chat-send-failure')
    area.locator('input[type=file]').set_input_files(
        [{'name': STAGED_NAME.format(n), 'mimeType': 'text/plain', 'buffer': b'text'} for n in (1, 2)])
    field.fill('A draft that goes with its files')
    field.focus()
    still(page)
    error = {}
    page.route('**/api/chat/upload', lambda route: route.fulfill(
        status=500, content_type='application/json', body=json.dumps({'ok': False, 'error': error['words']}))
        if route.request.method == 'POST' else route.continue_())

    def settled():
        """The line once the room rests and its stop agrees with its overflow (scroll_fade.js answers in a frame)."""
        still(page)
        page.wait_for_function(f"id => {{ const s = ({LINE_KEYS})(id); return (s.stop === '0') === s.overflows; }}",
                               arg=field_id)
        return page.evaluate(LINE_KEYS, field_id)

    def fails(words):
        """Send from the field, failing with ``words``."""
        error['words'] = words
        field.focus()
        page.keyboard.press('Enter')
        page.wait_for_function(f"([id, said]) => ({LINE_KEYS})(id).said === said",
                               arg=[field_id, 'Upload error: ' + words], timeout=15_000)
        return settled()

    # Five lines or so on the phone, two at a desk's reading width.
    stale = fails('Saved attachment “quarterly-report-final.pdf” is unavailable: the copy kept with this draft could '
                  'not be read on this device. Remove it or attach it again from its folder, then press Send to try '
                  'again with the words you wrote.')
    page.set_viewport_size({'width': 1440, 'height': 667})
    desk = settled()
    page.set_viewport_size({'width': 375, 'height': 667})
    narrow = settled()
    field.focus()
    passed = []
    while len(passed) < 3 and passed[-1:] != ['line']:
        page.keyboard.press('Shift+Tab')
        passed.append(page.evaluate(LINE_KEYS, field_id)['focus'])
    reached = page.evaluate(LINE_KEYS, field_id)
    for _ in range(2):
        page.keyboard.press('PageDown')
    page.wait_for_function(f"id => ({LINE_KEYS})(id).left < 1", arg=field_id)
    read = page.evaluate(LINE_KEYS, field_id)
    name = f'send-failure-keys-{shell_ui["engine"]}'
    shot(page, name)
    fit = fails('disk full')
    middle = fails('The copy kept with this draft could not be read; attach the file again, then press Send.')
    page.evaluate('window.__viewport(240)')
    page.wait_for_function("document.body.classList.contains('keyboard-open')")
    typing = settled()
    box = line.bounding_box()
    page.touchscreen.tap(box['x'] + box['width'] / 2, box['y'] + box['height'] / 2)
    tapped = settled()
    field.blur()
    page.evaluate('window.__viewport(667)')
    page.wait_for_function("!document.body.classList.contains('keyboard-open')")
    down = settled()
    field.focus()
    page.keyboard.type('!')
    cleared = settled()
    shown = {'stale': stale, 'desk': desk, 'narrow': narrow, 'reached': reached, 'read': read, 'fit': fit,
             'middle': middle, 'typing': typing, 'tapped': tapped, 'down': down}
    facts(name, {**shown, 'passed': passed, 'cleared': cleared})
    assert all(s['role'] == 'alert' and s['name'] is None and s['described'] for s in shown.values()), (
        "the field's alert and description throughout, no label over its words", shown)
    assert stale['overflows'] and stale['stop'] == '0' and stale['focus'] == 'field', (
        'words past its lines: a stop, the focus left in the field', stale)
    assert desk['stop'] is None and narrow['stop'] == '0', (
        "a desk's reading width shows them whole, the phone's again does not", desk, narrow)
    assert passed in (['line'], ['chat-plus', 'line']) and reached['ring'], (
        'Shift+Tab from the field reaches it, past "+" where Tab stops at buttons, with its ring', passed, reached)
    assert read['focus'] == 'line' and read['left'] < 1, ('its keys scroll it to its last word', read)
    assert fit['stop'] is None and fit['focus'] == 'field', ('words that fit: no stop', fit)
    assert middle['stop'] is None and typing['stop'] == '0' and down['stop'] is None, (
        "a short room's one line makes the same words a stop while the keyboard is up", middle, typing, down)
    assert typing['focus'] == tapped['focus'] == 'field' and tapped['keyboard'], (
        'a tap on it over the keyboard leaves the field its focus and the keyboard up', typing, tapped)
    assert cleared['said'] == '' and cleared['stop'] is None and not cleared['described'], (
        'an edit clears it, its stop and the description with it', cleared)


# A one-finger move over the staged row as the page's own handlers meet it: whether the keyboard's boundary lock
# cancels a sideways move and a vertical one (cancelable synthetic touches, which no browser scrolls for).
GESTURE = """strip => {
    const file = strip.querySelector('.attach-name'), r = file.getBoundingClientRect();
    const x = r.left + r.width / 2, y = r.top + r.height / 2;
    const move = (dx, dy) => {
        let cancelled = null;
        for (const [type, a, b] of [['touchstart', x, y], ['touchmove', x + dx, y + dy]]) {
            const event = new Event(type, {bubbles: true, cancelable: true});
            const touch = {identifier: 1, clientX: a, clientY: b, target: file};
            Object.defineProperty(event, 'touches', {value: [touch]});
            Object.defineProperty(event, 'changedTouches', {value: [touch]});
            file.dispatchEvent(event);
            if (type === 'touchmove') cancelled = event.defaultPrevented;
        }
        return cancelled;
    };
    return {sideways: move(-80, 6), vertical: move(4, 60)};
}"""


def touch_drag(page, start, end, steps=24):
    """A trusted one-finger drag (Chromium's touch input), straight from ``start`` to ``end`` (x, y)."""
    session = page.context.new_cdp_session(page)
    session.send('Input.dispatchTouchEvent', {'type': 'touchStart', 'touchPoints': [{'x': start[0], 'y': start[1]}]})
    for step in range(1, steps + 1):
        point = {'x': start[0] + (end[0] - start[0]) * step / steps, 'y': start[1] + (end[1] - start[1]) * step / steps}
        session.send('Input.dispatchTouchEvent', {'type': 'touchMove', 'touchPoints': [point]})
    session.send('Input.dispatchTouchEvent', {'type': 'touchEnd', 'touchPoints': []})
    session.detach()


@pytest.mark.parametrize('reply', [False, True], ids=['files', 'files-reply'])
@pytest.mark.parametrize('project_room', [False, True], ids=['main', 'project'])
def test_a_finger_swipes_a_short_rooms_files_into_view_and_taps_one(shell_ui, project_room, reply):
    """A short typing room's staged files lie in one sideways row (review A1). A finger's sideways drag over it
    scrolls it toward the files offscreen while the keyboard's boundary lock keeps vertical travel, and a tap on the ×
    of a file that started offscreen removes that file (review R1). With a staged reply too the files and the reply
    scroll together above the field's line, starting at its foot with the reply in sight (review R2): a finger's drag
    down brings the row of files whole into sight before the same sideways drag and tap. Chromium drives trusted touch
    drags; both engines check the page's own handlers with cancelable touches, as WebKit offers no trusted drag here."""
    page, field, field_id = loaded_browser_room(shell_ui, project_room, [LONG_LINE] * 12, width=667, height=375,
                                                addressed=reply)
    area = page.locator('#' + field_id.replace('input', 'input-area'))
    if reply:
        stage_reply(page, field_id)
    area.locator('input[type=file]').set_input_files(
        [{'name': STAGED_NAME.format(n), 'mimeType': 'text/plain', 'buffer': b'text'} for n in range(1, 5)])
    field.fill('A draft\nwith a second line\nand a third')
    field.focus()
    page.evaluate('window.__viewport(180)')
    page.wait_for_function("document.body.classList.contains('keyboard-open')")
    still(page)
    strip, wrap, line = (area.locator(s) for s in ('.chat-attachment-preview', '.chat-input-wrap', '.chat-text-row'))
    owned = strip.evaluate(GESTURE)
    # Vertical travel over the files belongs to the composer's own scroll toward them while a reply shares it.
    assert owned == {'sideways': False, 'vertical': not reply}, ('sideways to the row, vertical as it scrolls', owned)
    if shell_ui['engine'] != 'chromium':
        return
    name = f'staged-swipe{"-reply" if reply else ""}-{"project" if project_room else "main"}'
    clip = {'x': 0, 'y': 0, 'width': 667, 'height': 180}
    shot(page, f'{name}-before', clip)
    if reply:  # the reply in sight at the scroll's foot, the files above it; a drag down brings them
        quote, files = area.locator('.chat-quote--composer').bounding_box(), strip.bounding_box()
        assert files['y'] < wrap.bounding_box()['y'], ('the scroll starts at its foot, the files above', files)
        touch_drag(page, (quote['x'] + quote['width'] / 2, quote['y'] + 10), (quote['x'] + quote['width'] / 2, 175))
        still(page)
        files, top, sight = strip.bounding_box(), wrap.bounding_box()['y'], line.bounding_box()['y']
        assert files['y'] >= top - 0.5 and files['y'] + files['height'] <= sight + 0.5, ('the files whole', files, sight)
        shot(page, f'{name}-down', clip)
    last, box = area.locator('.attach-remove').last, strip.bounding_box()
    inside = lambda r: r['x'] >= box['x'] - 0.5 and r['x'] + r['width'] <= box['x'] + box['width'] + 0.5  # noqa: E731
    start = last.bounding_box()
    assert not inside(start), ('the last file starts offscreen', start, box)
    for _ in range(3):  # a finger repeats the drag when one stroke stops short of the last file
        y = box['y'] + box['height'] / 2
        touch_drag(page, (box['x'] + box['width'] - 30, y), (box['x'] + 30, y))
        still(page)
        if inside(last.bounding_box()):
            break
    travelled, end = strip.evaluate('el => el.scrollLeft'), last.bounding_box()
    shot(page, f'{name}-after', clip)
    facts(name, {'owned': owned, 'travelled': travelled, 'start': start, 'end': end, 'strip': box})
    assert travelled > 0 and inside(end), ('a sideways drag brings the last file whole into view', travelled, end, box)
    page.touchscreen.tap(end['x'] + end['width'] / 2, end['y'] + end['height'] / 2)
    remaining = area.locator('.attach-name').all_text_contents()
    assert remaining == [STAGED_NAME.format(n) for n in (1, 2, 3)], ('the tap removed the offscreen file', remaining)

# A search page of twenty matches, answered as the host answers a room's search (GET /api/chat/search).
SEARCH_PAGE = {'candidates': [{'role': 'assistant', 'text': f'Heron count {n}: the grey heron stood in the shallows.',
                               'ts': f'2026-11-03T16:{n:02d}:00Z', 'history_id': f'chat:heron-{n}',
                               'history_position': {'source': 'chat:fixture', 'offset': 200 + n}} for n in range(20)],
               'next_cursor': None, 'has_more': False, 'searched': {'beginning': True}}
# An open search while typing, against the composer: where each ends, and whether the search field, every match the list
# shows and the composer's own controls take a press at their visible centre.
FIND_OVER_COMPOSER = """id => {
    const area = document.getElementById(id.replace(/input$/, 'input-area'));
    const room = area.closest('.chat-instance-panel') || document.getElementById('page-chat');
    const sheet = room.querySelector('.chat-find'), list = sheet.querySelector('.chat-find-results');
    const box = el => el.getBoundingClientRect();
    const reached = (el, within = el) => { const r = box(el), v = box(within);
        const top = Math.max(r.top, v.top), bottom = Math.min(r.bottom, v.bottom, visualViewport.height);
        if (bottom - top < 1) return null;
        const hit = document.elementFromPoint((r.left + r.right) / 2, (top + bottom) / 2);
        return Boolean(hit && el.contains(hit)); };
    return {keyboard: document.body.classList.contains('keyboard-open'), sheetBottom: box(sheet).bottom,
        barBottom: box(sheet.querySelector('.chat-find-bar')).bottom,
        areaTop: box(area).top, results: list.querySelectorAll('.chat-find-result').length,
        shown: [...list.querySelectorAll('.chat-find-result')].map(el => reached(el, list)).filter(v => v !== null),
        field: reached(sheet.querySelector('.chat-find-input')),
        composer: ['textarea', '.chat-send-inline', '.chat-plus-btn'].map(s => reached(area.querySelector(s)))};
}"""


@pytest.mark.parametrize('size', [(375, 667, 295, False), (667, 375, 180, False), (667, 375, 180, True)],
                         ids=['portrait-295', 'landscape-180', 'landscape-180-files'])
@pytest.mark.parametrize('project_room', [False, True], ids=['main', 'project'])
def test_an_open_search_ends_above_the_typing_composer(shell_ui, project_room, size):
    """A sheet covers what lies under it while it owns the interaction (the owner's cover rule, 30.11), never the room's
    own controls, and they never cover it (review N5): while typing on a short screen an open search with twenty matches
    ends above the composer and its matches scroll inside it, so the search field, every match it shows and the
    composer's controls each take their press. A room too short for the sheet's field row above a composer holding four
    staged files keeps that row, in the sheet, over the files: the search field and the composer's field, Send and "+"
    still take their press."""
    width, height, visible, files = size
    page, field, field_id = loaded_browser_room(shell_ui, project_room, [LONG_LINE] * 12, width=width, height=height)
    if files:
        page.locator('#' + field_id.replace('input', 'input-area')).locator('input[type=file]').set_input_files([
            {'name': f'project-design-review-attachment-{n}.txt', 'mimeType': 'text/plain', 'buffer': b'text'}
            for n in range(1, 5)])
    page.route('**/api/chat/search?*', lambda route: route.fulfill(json=SEARCH_PAGE))
    scope = '.project-panel .chat-instance-panel' if project_room else '#page-chat'
    # A press in the feed (above a resting composer, which holds the staged files lower in the short room).
    page.locator('#' + field_id.replace('input', 'messages')).click(position={'x': 40, 'y': 100 if files else 200})
    page.keyboard.press('ControlOrMeta+f')
    page.wait_for_function("s => document.querySelector(s + ' .chat-find input') === document.activeElement", arg=scope)
    page.keyboard.type('heron')
    page.wait_for_function("s => document.querySelectorAll(s + ' .chat-find-result').length === 20", arg=scope)
    page.evaluate('h => window.__viewport(h)', visible)
    page.wait_for_function("document.body.classList.contains('keyboard-open')")
    still(page)
    measured = page.evaluate(FIND_OVER_COMPOSER, field_id)
    name = (f'find-over-composer-{width}x{height}{"-files" if files else ""}-{"project" if project_room else "main"}'
            f'-{shell_ui["engine"]}')
    facts(name, measured)
    shot(page, name, {'x': 0, 'y': 0, 'width': width, 'height': visible})
    assert measured['keyboard'] and measured['results'] == 20, measured
    assert measured['sheetBottom'] >= measured['barBottom'] - 0.5, ('the sheet holds its own field row', measured)
    assert measured['field'], ('the search field takes its press', measured)
    assert all(measured['composer']), ("the composer's controls take theirs", measured)
    if not files:
        assert measured['sheetBottom'] <= measured['areaTop'] + 0.5, ('the sheet ends above the composer', measured)
        assert measured['shown'] and all(measured['shown']), ('every match the sheet shows takes its press', measured)


CAP = """id => { const f = document.getElementById(id); return {height: f.getBoundingClientRect().height,
    cap: parseFloat(getComputedStyle(f).maxHeight), sizing: f.dataset.sizing,
    keyboard: document.body.classList.contains('keyboard-open')}; }"""


@pytest.mark.parametrize('project_room', [False, True], ids=['main', 'project'])
def test_a_long_draft_gets_its_resting_cap_back_after_a_dismissal_without_resize(shell_ui, project_room):
    page = phone(shell_ui)
    page.route('**/api/chat/history**', lambda route: route.fulfill(json=history(['Saved line.'] * 5)))
    page.goto(shell_ui['url'])
    page.locator('#chat-messages[data-history-hydrated="true"]').wait_for()
    field, field_id = room_field(page, project_room)
    field.fill('\n'.join(['A long draft with wrapped words'] * 12))
    settle(page)
    measured = {'rest': page.evaluate(CAP, field_id)}
    field.focus()
    page.evaluate('window.__viewport(250)')
    page.wait_for_function("document.body.classList.contains('keyboard-open')")
    settle(page)
    settle(page)
    measured['keyboard'] = page.evaluate(CAP, field_id)
    page.evaluate("id => { document.getElementById(id).blur(); window.__viewport(844, false); }", field_id)
    for _ in range(3):
        settle(page)
    measured['dismissed'] = page.evaluate(CAP, field_id)
    name = f'long-draft-cap-after-dismissal-{"project" if project_room else "main"}-{shell_ui["engine"]}'
    facts(name, measured)
    shot(page, name)
    assert measured['keyboard']['height'] == measured['keyboard']['cap'] == 62, measured
    assert not measured['dismissed']['keyboard'] and measured['dismissed']['cap'] == 140, measured
    assert measured['dismissed']['height'] == measured['rest']['height'] == 140, measured
    assert field.input_value().count('\n') == 11


# The caret's line `y` counted from the end (no line after the caret's wraps). `shown`: the reader sees it, the one
# meaning the field's sizing keeps it by (chat_input_sizing.js caretRowShown); `whole`: its full line box in view.
CARET = r"""async f => {
    const { caretRowShown } = await import('/static/modules/chat_input_sizing.js');
    const s = getComputedStyle(f), line = parseFloat(s.lineHeight);
    const start = parseFloat(s.paddingTop), end = parseFloat(s.paddingBottom);
    const rows = Math.round((f.scrollHeight - start - end) / line);
    const y = start + line * (rows - (f.value.slice(f.selectionEnd).split('\n').length - 1) - 1);
    return {top: f.scrollTop, height: f.clientHeight, width: f.getBoundingClientRect().width, extent: f.scrollHeight, y, line,
        shown: caretRowShown({top: f.scrollTop, height: f.clientHeight}, y, line),
        whole: f.scrollTop <= y + 1 && y + line <= f.scrollTop + f.clientHeight + 1,
        selection: [f.selectionStart, f.selectionEnd], focused: document.activeElement === f};
}"""

WRAPPED_DRAFT = '\n'.join([LONG_LINE.strip()] * 6 + [f'Line {n:02d}.' for n in range(20)])


@pytest.mark.parametrize('project_room', [False, True], ids=['main', 'project'])
def test_a_widening_telegram_composer_keeps_its_visible_middle_caret(shell_ui, project_room):
    page, field, _ = loaded_telegram_room(shell_ui, project_room, True, [LONG_LINE] * 12)
    field.focus()
    page.evaluate('window.__viewport(250)')
    page.wait_for_function("document.body.classList.contains('keyboard-open')")
    still(page)
    text = WRAPPED_DRAFT
    page.keyboard.insert_text(text)
    i = text.index('Line 09') + 3
    field.evaluate('(f, i) => f.setSelectionRange(i, i)', i)
    page.keyboard.insert_text('x')
    text = text[:i] + 'x' + text[i:]
    field.evaluate('(f, g) => { f.scrollTop = g.y - parseFloat(getComputedStyle(f).paddingTop); }', field.evaluate(CARET))
    still(page)
    narrow = field.evaluate(CARET)
    assert narrow['whole'] and narrow['top'] > 0, narrow
    page.evaluate('window.__viewport(508)')
    still(page)
    wide = field.evaluate(CARET)
    facts(f'composer-caret-widening-{"project" if project_room else "main"}-{shell_ui["engine"]}',
          {'narrow': narrow, 'wide': wide})
    assert wide['width'] > narrow['width'] and wide['y'] < narrow['y'], (narrow, wide)
    assert wide['whole'] and wide['focused'] and wide['selection'] == narrow['selection'], (narrow, wide)
    assert field.input_value() == text


@pytest.mark.parametrize('reveal', ['engine', 'caret-box'])
@pytest.mark.parametrize('project_room', [False, True], ids=['main', 'project'])
def test_a_caret_moved_without_an_edit_stays_in_view_when_its_row_narrows_the_field(shell_ui, project_room, reveal):
    """`caret-box`: the place Linux Chromium's own reveal leaves (its caret box, shorter than the line, at the top
    edge; the line box 1.3 px above it), made here in every engine: still a caret the reader sees and keeps."""
    page, field, field_id = loaded_telegram_room(shell_ui, project_room, True, [LONG_LINE] * 12)
    field.focus()
    page.evaluate('window.__viewport(250)')
    page.wait_for_function("document.body.classList.contains('keyboard-open')")
    still(page)
    page.keyboard.insert_text(WRAPPED_DRAFT)
    for _ in range(10):
        page.keyboard.press('ArrowUp')
    settle(page)
    if reveal == 'caret-box':
        field.evaluate('(f, g) => { f.scrollTop = Math.ceil(g.y + 2); }', field.evaluate(CARET))
        still(page)
    moved = field.evaluate(CARET)
    assert moved['shown'] and moved['selection'][1] < len(WRAPPED_DRAFT) - 60, moved
    assert reveal == 'engine' or not moved['whole'], moved  # the line box starts above the top edge
    area = '#' + re.sub(r'input$', 'input-area', field_id)
    page.locator(f'{area} .chat-send-inline').evaluate('''b => { b.closest('.chat-send-group').dataset.busy = '1';
        b.disabled = true; b.textContent = b.title = 'Sending'; b.style.minWidth = `${b.offsetWidth + 40}px`; }''')
    still(page)
    narrowed = field.evaluate(CARET)
    facts(f'composer-caret-unedited-{reveal}-{"project" if project_room else "main"}-{shell_ui["engine"]}',
          {'moved': moved, 'narrowed': narrowed})
    assert narrowed['width'] < moved['width'] and narrowed['y'] > moved['y'], (moved, narrowed)
    assert narrowed['shown'] and narrowed['focused'] and narrowed['selection'] == moved['selection'], (moved, narrowed)
    assert field.input_value() == WRAPPED_DRAFT


def test_the_typing_read_band_keeps_the_bars_edge_where_the_reach_reads_back_unresolved(shell_ui):
    page, field, _ = loaded_telegram_room(shell_ui, False, True, [LONG_LINE] * 12)
    field.focus()
    page.evaluate('window.__viewport(508)')
    page.wait_for_function("document.body.classList.contains('keyboard-open')")
    still(page)
    band = page.evaluate("""async () => {
        const { readBand } = await import('/modules/project_read_state.js');
        const bar = document.querySelector('#page-chat .chat-page-header'), feed = document.getElementById('chat-messages');
        const resolved = parseFloat(getComputedStyle(bar).getPropertyValue('--edge-reach'));
        const real = window.getComputedStyle;
        window.getComputedStyle = (el, pseudo) => {
            const style = real.call(window, el, pseudo);
            if (pseudo) return style;
            return new Proxy(style, { get: (target, key) => key === 'getPropertyValue'
                ? name => (name === '--edge-reach' ? 'clamp(0px, 508px - 47px - 250px, 32px)' : target.getPropertyValue(name))
                : (typeof target[key] === 'function' ? target[key].bind(target) : target[key]) });
        };
        // The band follows the edge's painted box, not the property: give the tint an overhang of 20 px below the bar
        // while the reach still reads back unresolved, and the band starts under it.
        const tint = bar.querySelector(':scope > .room-edge[data-edge="tint"]');
        try {
            const atBar = readBand(feed, bar, null).top;
            tint.style.height = `${bar.clientHeight + 20}px`;
            return { resolved, unresolved: getComputedStyle(bar).getPropertyValue('--edge-reach'),
                top: atBar, overhang: readBand(feed, bar, null).top, bar: bar.getBoundingClientRect().bottom };
        } finally { window.getComputedStyle = real; tint.style.removeProperty('height'); }
    }""")
    facts(f'typing-read-band-unresolved-{shell_ui["engine"]}', band)
    # The edge ends inside the bar, at its capsules: whatever the reach reads back as, the band starts at the bar.
    assert band['resolved'] == 0 and band['unresolved'].startswith('clamp('), band
    assert abs(band['top'] - band['bar']) <= 0.5, band
    assert abs(band['overhang'] - (band['bar'] + 20)) <= 0.5, ('the band follows the painted edge', band)


@pytest.mark.parametrize('project_room', [False, True], ids=['main', 'project'])
def test_a_shrinking_telegram_composer_keeps_its_visible_caret(shell_ui, project_room):
    page, field, _ = loaded_telegram_room(shell_ui, project_room, True, [LONG_LINE] * 12)

    def height(h):
        page.evaluate('h => window.__viewport(h)', h)
        still(page)

    def draft_view(*, shrink=False):
        return field.evaluate(r'''(f, shrink) => {
            if (shrink) window.__viewport(250);
            const s = getComputedStyle(f), line = parseFloat(s.lineHeight);
            const start = parseFloat(s.paddingTop), end = parseFloat(s.paddingBottom);
            const rows = Math.round((f.scrollHeight - start - end) / line);
            const hardAfter = f.value.slice(f.selectionEnd).split('\n').length - 1;
            const y = start + line * (rows - hardAfter - 1);
            return { top: f.scrollTop, height: f.clientHeight, width: f.clientWidth, extent: f.scrollHeight, y, line,
                selection: [f.selectionStart, f.selectionEnd], focused: document.activeElement === f };
        }''', shrink)

    def visible(g):
        return g['top'] <= g['y'] + 1 and g['y'] + g['line'] <= g['top'] + g['height'] + 1

    field.focus()
    samples = {}
    for scenario in ('end', 'wrapped-end', 'middle', 'reading'):
        height(508)
        field.press('ControlOrMeta+A')
        text = '\n'.join(f'Line {n:02d}.' for n in range(4 if scenario == 'end' else 20))
        if scenario != 'end':
            line = field.evaluate('''f => {
                const s = getComputedStyle(f), ink = document.createElement('canvas').getContext('2d');
                ink.font = `${s.fontWeight} ${s.fontSize} ${s.fontFamily}`;
                let line = 'Check dates:';
                for (let n = 1; n <= 31 && ink.measureText(`${line} ${n}`).width < f.clientWidth - 20; n++) line += ` ${n}`;
                return line;
            }''')
            text = {'wrapped-end': f'Keep this note.\n{line}', 'middle': f'{line}\n{text}',
                    'reading': text + '\n' + '\n'.join([line] * 13)}[scenario]
        page.keyboard.insert_text(text)
        if scenario == 'middle':
            i = text.index('Line 09') + 3
            field.evaluate('(f, i) => f.setSelectionRange(i, i)', i)
            page.keyboard.insert_text('x')
            text = text[:i] + 'x' + text[i:]
            field.evaluate('(f, g) => { f.scrollTop = g.y + g.line + 5 - f.clientHeight; }', draft_view())
        if scenario == 'reading':
            field.evaluate('f => { f.scrollTop = 38; }')
        before = draft_view()
        assert visible(before) == (scenario != 'reading'), (scenario, before)
        capped = draft_view(shrink=True)
        still(page)
        after = draft_view()
        samples[scenario] = {'before': before, 'capped': capped, 'folded': after}
        if scenario != 'end':
            assert capped['height'] == after['height'] and capped['width'] > after['width'], (capped, after)
            assert after['extent'] > capped['extent'], (capped, after)
        assert after['height'] < before['height'] and after['focused'] and after['selection'] == before['selection']
        assert field.input_value() == text
        if scenario == 'reading':
            assert before['top'] == after['top'] == 38, (scenario, before, after)
            page.keyboard.insert_text('!')
            typed = samples[scenario]['typed'] = draft_view()
            assert field.input_value() == text + '!' and visible(typed), typed
        else:
            assert visible(after), (scenario, before, capped, after)
    facts(f'composer-caret-{"project" if project_room else "main"}-{shell_ui["engine"]}', samples)


# The feed's end reserve for focus against what floats over its end, with the keyboard up and a draft in the field.
END_RESERVE = """() => { const feed = document.querySelector('#chat-messages'), button = document.querySelector('#page-chat .chat-scroll-bottom-btn');
    const area = document.querySelector('#chat-input-area');
    return { open: document.body.classList.contains('keyboard-open'), shown: getComputedStyle(button).visibility === 'visible',
        reserve: feed.getBoundingClientRect().bottom - parseFloat(getComputedStyle(feed).scrollPaddingBottom),
        button: button.getBoundingClientRect().top, composer: area.getBoundingClientRect().top,
        air: [getComputedStyle(feed).getPropertyValue('--composer-air').trim(), getComputedStyle(area).getPropertyValue('--composer-air').trim()] }; }"""


@pytest.mark.parametrize('height,draft', [(508, 'short'), (380, 'long'), (238, 'short')])
def test_the_feeds_end_reserve_clears_a_floating_scroll_to_latest_while_typing(shell_ui, height, draft):
    """While the keyboard is up the composer keeps only its typing air, and ↓ floats above its capsule row: the feed reads
    the same air as the composer (the room's), so its end reserve for keyboard focus begins at or above both, at every
    visual viewport and draft length (DESIGN "A room's edges")."""
    texts = ['Review note ' + str(i) + '. ' + 'words ' * (i % 14 + 1) for i in range(56)]
    page, field, _ = loaded_browser_room(shell_ui, False, texts, addressed=True)
    field.fill('notes' if draft == 'short' else '\n'.join(['unfinished draft'] * 12))
    field.focus()
    page.evaluate('h => window.__viewport(h)', height)
    page.wait_for_function("document.body.classList.contains('keyboard-open')")
    still(page)
    page.locator('#chat-messages').evaluate("f => { f.scrollTop = f.scrollHeight - 1450; f.dispatchEvent(new Event('scroll')); }")
    page.wait_for_selector('#page-chat .chat-scroll-bottom-btn.visible', timeout=3000)
    still(page)
    state = page.evaluate(END_RESERVE)
    assert state['open'] and state['shown'], ('the case: typing with ↓ shown', state)
    assert state['air'][0] == state['air'][1], ('the feed reads the composer\'s air', state)
    assert state['reserve'] <= min(state['button'], state['composer']) + 0.5, ('the end reserve clears ↓ and the composer', state)


# Where the feed and the composer stand: the visible history rows, the feed's scroll, the composer's box, the field's top.
FEED_PLACE = """() => { const feed = document.querySelector('#chat-messages'), area = document.querySelector('#chat-input-area');
    const rows = [...feed.querySelectorAll('[data-history-id]')].filter((row) => { const box = row.getBoundingClientRect();
        return box.height > 1 && box.top < 150 && box.bottom > 50; }).slice(-3).map((row) => [row.dataset.historyId, row.getBoundingClientRect().top]);
    return { rows, scroll: feed.scrollTop, area: area.offsetHeight, field: area.querySelector('.chat-field').getBoundingClientRect().top,
        lit: area.classList.contains('drag-active') }; }"""
FILE_DRAG = """type => { const data = new DataTransfer(); data.items.add(new File(['x'], 'drag.txt'));
    document.querySelector('#chat-messages').dispatchEvent(new DragEvent(type, { bubbles: true, cancelable: true, dataTransfer: data })); }"""


def test_a_file_drag_over_a_typed_draft_keeps_the_feed_still_in_a_short_room_with_a_reply_and_files(shell_ui):
    """The words of a file drag take a line of their own above a typed draft and the composer rises into the air above
    it, so the feed keeps its place: also in a short tablet room whose composer holds a staged reply and files, where
    the wrap sets its own margins (DESIGN "Composer owner controls")."""
    page, field, _ = docked_room(shell_ui, False, width=1180, height=820, touch=True, addressed=True)
    stage_reply(page, 'chat-input')
    page.locator('#chat-input-area input[type=file]').set_input_files(
        [{'name': f'file-{i}.txt', 'mimeType': 'text/plain', 'buffer': b'x'} for i in range(4)])
    field.fill('Typed draft')
    field.focus()
    page.evaluate('window.__viewport(295)')
    still(page)
    page.locator('#chat-messages').evaluate('feed => { feed.scrollTop = feed.scrollHeight; }')
    still(page)
    rest = page.evaluate(FEED_PLACE)
    assert rest['rows'] and not rest['lit'], ('the case: a row of the feed on screen, no drag', rest)
    page.evaluate(FILE_DRAG, 'dragover')
    page.wait_for_function("document.querySelector('#chat-input-area').classList.contains('drag-active')")
    still(page)
    held = page.evaluate(FEED_PLACE)
    assert held['field'] < rest['field'] - 1, ("the field rose for the words' line", rest, held)
    assert (held['rows'], held['scroll'], held['area']) == (rest['rows'], rest['scroll'], rest['area']), ('the feed kept its place', rest, held)
    page.evaluate(FILE_DRAG, 'dragleave')
    page.wait_for_function("!document.querySelector('#chat-input-area').classList.contains('drag-active')")
    still(page)
    after = page.evaluate(FEED_PLACE)
    assert (after['rows'], after['scroll'], after['area'], after['field']) == (rest['rows'], rest['scroll'], rest['area'], rest['field']), (rest, after)
