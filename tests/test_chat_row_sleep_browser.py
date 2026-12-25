"""Rows asleep keep their own size when what they show changes without a new width (owner 20.10, 3A; review REV1).

A row far from the screen sleeps (chat_row_sleep.js, style.css `> [data-laid]`) only at the size it was laid out at.
Two things change a row's size without touching the feed's width:
- the theme: a theme may size a row (its rules are free to). The product's themes now draw the recorded answer at one
  size (DESIGN "Quiz card": dark's `Your choice` is "a tab on its top edge moving no line"), so a rule keyed to the
  theme alone (THEME_SIZED) gives the dark answered question more room. A theme switch wakes every row and they sleep
  again at their new size, both ways, and the reading owner places the reader again (the answered question above
  changed size at once, in one layout): a passage read mid-history stays where it was, and a reader at the newest
  message stays there;
- a late canonical answer adding the owner's words to a question far above the passage: the reading owner restores
  the passage inside its write, and the row the write changed is laid out before it does (`flush`), so the passage
  stays where it was, at once, two frames later and once the row sleeps again;
- a row above the passage growing outside any write (a work card's buttons arriving after an older page): the reading
  owner hears the rows around the passage and takes the growth back; rows sleep only far from the view (and a history
  control never), so the passage stays;
- the newest card arriving at the end the reader follows before the row-sleep observer has said where it is (its report
  late, or frames running back to back before the page is laid out): a row it has not reported is not far, so the card
  stays awake and the reader stays at the end (marked before its first layout, WebKit skipped it at the placeholder
  size and the end stayed 37 px short), while rows far above still sleep.
- a warm return from another page at the same width (Settings): rows far above the passage were measured at this
  width already, and a leave that changes no width, theme or language forgets none of them — the marks stay through the
  leave and the return and no row is rewritten, while the reader's scroll, passage and words read are where they were;
  one genuine window jump afterwards still wakes every row, lays it out at the new width and sleeps it again at its new
  size, and the words read in the middle of a long message stay where they were, however the width wraps it;
The feed has no engine scroll anchoring (style.css): in every check the reading owner alone holds the passage.
Uses the static-server fixtures; never starts the runtime or reads live data."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from tests import test_subscription_setup_browser as setup_browser
from tests.test_design_system_gate_browser import open_nav, rest, save_evidence, seed_page
from tests.test_header_question_a_browser import SETTLED
from tests.test_task_card_b_browser import _at, _done, _say, _settle, _skip_without_smoke, card_room

subscription_ui = setup_browser.subscription_ui
pytestmark = [pytest.mark.ui_browser]

# A row whose size the theme sets: the answered question gains room under the dark theme alone (see the docstring).
THEME_SIZED = """document.addEventListener('DOMContentLoaded', () => { const style = document.createElement('style');
    style.textContent = 'html[data-theme="dark"] #chat-messages .chat-quiz-card[data-quiz-id="q-settled"] { padding-block-end: 40px; }';
    document.head.append(style); });"""
FRAMES = "async n => { for (let i = 0; i < n; i += 1) await new Promise(r => requestAnimationFrame(r)); }"
# The answered question's row: the height it keeps, the height it has once woken for a moment, whether it sleeps.
QUESTION = """() => { const row = document.querySelector('#chat-messages [data-quiz-id="q-settled"]').closest('.chat-bubble');
    const laid = row.hasAttribute('data-laid'), kept = row.getBoundingClientRect().height;
    row.removeAttribute('data-laid'); const own = row.getBoundingClientRect().height;
    if (laid) row.setAttribute('data-laid', '');
    return { kept, own, laid, theme: document.documentElement.dataset.theme }; }"""
NEWEST_GAP = "() => { const f = document.querySelector('#chat-messages'); return f.scrollHeight - f.clientHeight - f.scrollTop; }"
LATE_ANSWER = """async () => {
    const frame = () => new Promise(r => requestAnimationFrame(r));
    const feed = document.querySelector('#chat-messages');
    feed.dispatchEvent(new WheelEvent('wheel', { deltaY: -1 }));
    feed.scrollTop = feed.scrollHeight / 2;
    for (let i = 0; i < 45; i += 1) await frame();
    const top = feed.getBoundingClientRect().top;
    const passage = [...feed.children].find(n => n.getBoundingClientRect().top >= top);
    const row = document.querySelector('#chat-messages [data-quiz-id="q-settled"]').closest('.chat-bubble');
    const take = () => ({ y: passage.getBoundingClientRect().top, h: row.getBoundingClientRect().height,
        laid: row.hasAttribute('data-laid'), above: row.getBoundingClientRect().bottom < top });
    const before = take();
    window.__ouroWs.emit('quiz_state', { quiz_id: 'q-settled', task_id: 'task-settled', chat_id: 1, state: 'answered',
        answered_index: 1, comment: 'These are my recorded words. '.repeat(100) });
    const sync = take(); await frame(); await frame(); const after = take();
    for (let i = 0; i < 45; i += 1) await frame();
    return { before, sync, after, settled: take() }; }"""
# The theme changes while the reader is mid-history, the answered question far above the passage.
THEME_AT_PASSAGE = """async () => {
    const frame = () => new Promise(r => requestAnimationFrame(r));
    const frames = async (n) => { for (let i = 0; i < n; i += 1) await frame(); };
    const feed = document.querySelector('#chat-messages');
    feed.dispatchEvent(new WheelEvent('wheel', { deltaY: -1 }));
    feed.scrollTop = feed.scrollHeight / 2;
    await frames(45);
    const top = feed.getBoundingClientRect().top;
    const passage = [...feed.children].find(n => n.getBoundingClientRect().bottom > top + 1 && n.getBoundingClientRect().height > 0);
    const at = () => passage.getBoundingClientRect().top;
    const before = at(), moves = [];
    for (const theme of ['light', 'dark']) { window.ouroTheme.set(theme); await frames(45); moves.push(at() - before); }
    return { moves }; }"""
# A row a little above the passage grows by itself (no write of the reading owner): the reading owner takes it back.
GROWS_ABOVE = """async () => {
    const frame = () => new Promise(r => requestAnimationFrame(r));
    const feed = document.querySelector('#chat-messages');
    feed.dispatchEvent(new WheelEvent('wheel', { deltaY: -1 }));
    feed.scrollTop = feed.scrollHeight / 3;
    for (let i = 0; i < 45; i += 1) await frame();
    const top = feed.getBoundingClientRect().top;
    const rows = [...feed.children];
    const passage = rows.find(n => n.getBoundingClientRect().bottom > top + 1 && n.getBoundingClientRect().height > 0);
    const above = rows[rows.indexOf(passage) - 3];
    const before = passage.getBoundingClientRect().top;
    const grown = above.getBoundingClientRect().height;
    const extra = document.createElement('p'); extra.textContent = 'Arrived later. '.repeat(60); above.append(extra);
    await frame(); await frame();
    return { moved: passage.getBoundingClientRect().top - before, grew: above.getBoundingClientRect().height - grown,
        passageLaid: passage.hasAttribute('data-laid'), control: document.querySelector('#chat-messages > .chat-load-older')?.hasAttribute('data-laid') ?? null }; }"""


@pytest.fixture(params=['webkit', 'chromium'])
def sleep_ui(request, monkeypatch):
    monkeypatch.setenv('OUROBOROS_UI_BROWSER_ENGINE', request.param)
    ui = request.getfixturevalue('subscription_ui')
    ui['engine'] = request.param
    return ui


def test_rows_asleep_wake_for_a_theme_and_for_a_late_answer_above_the_passage(sleep_ui, tmp_path):
    page = seed_page(sleep_ui, 390, 844, telegram=True)
    page.add_init_script("localStorage.setItem('ouroboros.theme', 'dark')")
    page.add_init_script(THEME_SIZED)
    page.emulate_media(color_scheme='dark')
    start = datetime(2026, 10, 19, 15, 20, tzinfo=timezone.utc)
    rows = [{'role': 'assistant', 'msg_type': 'quiz', 'task_id': 'task-settled', 'chat_id': 1, 'ts': SETTLED['asked_at'],
             'text': SETTLED['question'], 'quiz': {k: v for k, v in SETTLED.items() if k != 'question'}}]
    rows += [{'role': 'user', 'chat_id': 1, 'text': f'Reading row {i}. ' + 'Some words to read. ' * 12,
              'ts': (start + timedelta(minutes=i)).isoformat(), 'row_address': f'main-row-{i}'} for i in range(130)]
    page.route('**/api/chat/history*', lambda route: route.fulfill(json={'messages': rows, 'progress': [],
                                                                          'profile_scope': setup_browser.PREVIEW_SCOPE}))
    facts = {'engine': sleep_ui['engine']}
    try:
        page.goto(sleep_ui['url'] + '/')
        page.wait_for_selector('#chat-input', state='attached')
        page.wait_for_function("document.querySelectorAll('#chat-messages > *').length > 120")
        rest(page)
        page.evaluate(FRAMES, 45)
        page.evaluate("document.querySelector('#chat-messages').scrollTop = document.querySelector('#chat-messages').scrollHeight")
        page.evaluate(FRAMES, 35)
        for theme in ('dark', 'light', 'dark'):
            page.evaluate("theme => window.ouroTheme.set(theme)", theme)
            page.evaluate(FRAMES, 45)
            facts.setdefault('newest', []).append(page.evaluate(NEWEST_GAP))
            facts.setdefault('themes', []).append(page.evaluate(QUESTION))
        facts['late'] = page.evaluate(LATE_ANSWER)
        facts['grows'] = page.evaluate(GROWS_ABOVE)
        facts['themeAtPassage'] = page.evaluate(THEME_AT_PASSAGE)
    finally:
        save_evidence(tmp_path, f'row-sleep-{sleep_ui["engine"]}', facts)
        print(json.dumps(facts))
        page.close()
    dark, light, again = facts['themes']
    assert dark['laid'] and light['laid'] and again['laid'], ('far from the screen, the answered question sleeps', facts)
    assert light['own'] < dark['own'], ('the light theme gives the answered question less room: the row is shorter', facts)
    for state in facts['themes']:
        assert abs(state['kept'] - state['own']) <= 0.5, ('asleep, the row keeps its own size in either theme', facts)
    for gap in facts['newest']:
        assert abs(gap) <= 1, ('at the newest message, a theme switch keeps the reader there', facts)
    late = facts['late']
    assert late['before']['laid'] and late['before']['above'], ('the question sleeps above the passage', facts)
    assert late['settled']['h'] > late['before']['h'] + 500, ('the late answer grew the row', facts)
    for moment in ('sync', 'after', 'settled'):
        assert abs(late[moment]['y'] - late['before']['y']) <= 1, (f'the passage stays ({moment})', facts)
    assert late['settled']['laid'], ('and the row sleeps again at its new size', facts)
    grows = facts['grows']
    assert grows['grew'] > 100 and not grows['passageLaid'], ('a row above grew; the passage near the view is uncontained', facts)
    assert abs(grows['moved']) <= 1, ('the reading owner holds the passage when a row above it grows by itself', facts)
    assert grows['control'] in (False, None), ('a history control never sleeps', facts)
    for moved in facts['themeAtPassage']['moves']:
        assert abs(moved) <= 1, ('a theme switch keeps the passage being read where it was', facts)


# Only the row-sleep owner's IntersectionObserver (its root the feed, a screen around it) holds back what it says about
# the rows matching `window.__heldRows` until `window.__handOver()`; every other observer is the browser's own.
HOLD_REPORTS = """(() => {
    const Native = window.IntersectionObserver, held = [];
    window.IntersectionObserver = class extends Native {
        constructor(callback, options = {}) {
            const owner = options.rootMargin === '100% 0px' && Boolean(options.root?.matches?.('#chat-messages'));
            if (owner) window.__ownerHeld = true;
            super(owner ? (entries, observer) => {
                const now = [];
                for (const entry of entries) {
                    if (window.__heldRows && entry.target.matches(window.__heldRows)) held.push(() => callback([entry], observer));
                    else now.push(entry);
                }
                if (now.length) callback(now, observer);
            } : callback, options);
        }
    };
    window.__handOver = () => { window.__heldRows = ''; for (const report of held.splice(0)) report(); };
})();"""
# A card's mark, and whether the reader is still at the newest message.
CARD = """id => { const feed = document.querySelector('#chat-messages');
    const card = feed.querySelector(`:scope > [data-task-id="${id}"]`);
    return { laid: card.hasAttribute('data-laid'), atEnd: feed.scrollTop + feed.clientHeight >= feed.scrollHeight - 2 }; }"""


@pytest.mark.parametrize("engine,width,height", [("webkit", 390, 844), ("chromium", 1100, 750)])
def test_the_newest_card_stays_awake_until_the_observer_has_placed_it(engine, width, height):
    playwright = _skip_without_smoke()
    with playwright.sync_playwright() as pw, card_room(pw, engine, "light", width, height) as room:
        page = room["page"]
        page.add_init_script(HOLD_REPORTS)
        room["load"]()
        notes = range(14)
        room["emit"]([_say(f"n-{i}", "A delivery note, checked line by line and read in full. " * 5, _at(f"22:{10 + i}"),
                           model="model-bravo-5.5") for i in notes] + [_done(f"n-{i}", _at(f"22:{10 + i}:30")) for i in notes])
        _settle(page)
        page.locator("#chat-scroll-bottom").evaluate("b => b.classList.contains('visible') && b.click()")
        page.wait_for_function(f"() => ({CARD})('n-13').atEnd")
        page.wait_for_function(f"() => ({CARD})('n-0').laid")  # far above, a card sleeps
        assert page.evaluate("() => window.__ownerHeld") is True, "the hold reaches the row-sleep owner's observer"

        page.evaluate("() => { window.__heldRows = '[data-task-id=\"n-new\"]'; }")
        room["emit"]([_say("n-new", "One more delivery note, read in full. " * 3, _at("22:30"), model="model-bravo-5.5")])
        page.locator('#chat-messages > [data-task-id="n-new"]').wait_for(state="attached")
        page.evaluate(FRAMES, 40)
        assert page.evaluate(CARD, "n-new") == {"laid": False, "atEnd": True}, "not placed yet, it is not far: awake"
        page.evaluate("() => window.__handOver()")
        _settle(page)
        assert page.evaluate(CARD, "n-new") == {"laid": False, "atEnd": True}, "placed in view: it stays awake there"


# A recreated row-sleep controller cleared every mark on return. Catch even a transient loss that would
# make WebKit lay out the whole history before showing any of the new messages.
READ_MID = """async () => {
    const frame = () => new Promise(r => requestAnimationFrame(r));
    const frames = async (n) => { for (let i = 0; i < n; i += 1) await frame(); };
    const feed = document.querySelector('#chat-messages');
    const header = document.querySelector('#page-chat .chat-page-header');
    const { readBand } = await import('/static/modules/project_read_state.js');
    // The read band's top: the feed's top, or below the room's bar floating over it (the reading owner's own measure).
    window.__bandTop = () => readBand(feed, header, null).top;
    const textOf = (row) => { const walk = document.createTreeWalker(row, NodeFilter.SHOW_TEXT);
        for (let node = walk.nextNode(); node; node = walk.nextNode()) if (node.data.includes('Reading row')) return node; };
    // The words read in a row's text: the character just below the band's top, a few pixels into the block holding
    // it (its nearest box that is not inline), as the engine's caret finds it there (ARCHITECTURE §3.1 "Reading position").
    window.__wordAt = (row) => {
        const text = textOf(row); let block = text?.parentElement;
        while (block && getComputedStyle(block).display === 'inline') block = block.parentElement;
        if (!block) return null;
        const box = block.getBoundingClientRect(), x = box.left + Math.min(16, box.width / 2), y = window.__bandTop() + 1;
        const caret = document.caretPositionFromPoint?.(x, y) || document.caretRangeFromPoint?.(x, y);
        const node = caret?.offsetNode || caret?.startContainer, at = caret?.offset ?? caret?.startOffset;
        return node === text && text.length > 0 ? { text, at: Math.min(at, text.length - 1) } : null;
    };
    // Where those words stand, in px below the feed's top edge (where the reading owner measures every place).
    window.__wordTop = (word) => { const range = document.createRange();
        range.setStart(word.text, word.at); range.setEnd(word.text, word.at + 1);
        return range.getBoundingClientRect().top - feed.getBoundingClientRect().top; };
    feed.dispatchEvent(new WheelEvent('wheel', { deltaY: -1 }));
    feed.scrollTop = Math.round((feed.scrollHeight - feed.clientHeight) / 2);
    await frames(45);
    // Read from the middle of a long message (six lines or more): the row begins above the band, and a narrower width
    // wraps anew the words above the ones read, as with any reader in the middle of a long answer.
    const lines = (row) => { const range = document.createRange(); range.selectNodeContents(textOf(row) || row);
        const rects = [...range.getClientRects()].filter(r => r.width > 0);
        return rects.length ? new Set(rects.map(r => Math.round(r.top))).size : 0; };
    const band = window.__bandTop(), rows = [...feed.children];
    const from = rows.findIndex(row => row.getBoundingClientRect().bottom > band + 1 && row.getBoundingClientRect().height > 0);
    const row = rows.slice(Math.max(0, from)).find(row => textOf(row) && lines(row) >= 6);
    if (!row) return;
    const text = textOf(row), middle = document.createRange();
    middle.setStart(text, Math.floor(text.length / 2)); middle.setEnd(text, Math.floor(text.length / 2) + 1);
    const mid = middle.getBoundingClientRect();
    feed.dispatchEvent(new WheelEvent('wheel', { deltaY: -1 }));
    feed.scrollTop += Math.round(mid.top + mid.height / 2 - band);
    await frames(45);
}"""
# The reader mid-history: the passage being read (the first row crossing the feed's top), the words read (at the read
# band's top, in the long message that row reaches) and the rows far above it (a whole feed height above the view,
# past the sleep owner's near band) that were measured and sleep. The witness records every `data-laid` change on a row
# (with the width the feed had then) and every write that adds, removes or rewrites a row or touches what a sampled
# row shows.
ARM_WITNESS = """() => {
    const feed = document.querySelector('#chat-messages');
    const rows = [...feed.children], top = feed.getBoundingClientRect().top, band = window.__bandTop();
    const far = rows.filter(row => row.getBoundingClientRect().bottom < top - feed.clientHeight && row.hasAttribute('data-laid'));
    const passage = rows.findIndex(row => row.getBoundingClientRect().bottom > top + 1 && row.getBoundingClientRect().height > 0);
    const reading = rows.find(row => row.getBoundingClientRect().bottom > band + 1 && row.getBoundingClientRect().height > 0);
    const word = reading && window.__wordAt(reading);
    if (far.length < 12 || passage < 0 || !word || !(reading.getBoundingClientRect().top < band - 24))
        return { ok: false, far: far.length, passage, word: Boolean(word),
            readingTop: reading && reading.getBoundingClientRect().top, band };
    const sample = far.slice(0, 24);
    const warm = window.__warm = { sample: sample.map(row => rows.indexOf(row)), passage, rows: rows.length,
        width: feed.clientWidth, scrollTop: feed.scrollTop, heights: sample.map(row => row.getBoundingClientRect().height),
        passageTop: rows[passage].getBoundingClientRect().top, els: sample, passageEl: rows[passage],
        word, readingEl: reading, reading: rows.indexOf(reading), wordTop: window.__wordTop(word),
        wordText: word.text.data.slice(word.at, word.at + 24), readingTop: reading.getBoundingClientRect().top - top,
        marks: [], writes: [], widths: new Set([feed.clientWidth]) };
    const rowOf = (node) => { let el = node?.nodeType === 1 ? node : node?.parentElement;
        while (el && el.parentElement !== feed) el = el.parentElement; return el; };
    warm.observer = new MutationObserver(records => {
        warm.widths.add(feed.clientWidth);
        for (const record of records) {
            if (record.type === 'attributes') {
                if (sample.includes(record.target) && (record.oldValue === null || !record.target.hasAttribute('data-laid')))
                    warm.marks.push(rows.indexOf(record.target));
                continue;
            }
            const nodes = [...record.removedNodes, ...record.addedNodes];
            const rowChanged = record.target === feed && nodes.some(node => node.matches?.('.chat-bubble, .chat-live-card'));
            if (rowChanged || sample.includes(rowOf(record.target))) warm.writes.push({ kind: record.type });
        }
    });
    warm.observer.observe(feed, { childList: true, subtree: true, characterData: true, attributes: true,
        attributeOldValue: true, attributeFilter: ['data-laid'] });
    return { ok: true, far: far.length, sample: warm.sample, passage, rows: rows.length, width: warm.width,
        scrollTop: warm.scrollTop, heights: warm.heights, passageTop: warm.passageTop, band: band - top,
        reading: warm.reading, readingTop: warm.readingTop, wordTop: warm.wordTop, wordText: warm.wordText };
}"""
# A settled reading page again: the chat page shown, every sampled row still the same connected child of the feed and
# asleep. Nothing here counts frames — the wait is on the state itself.
SAMPLE_ASLEEP = """() => { const feed = document.querySelector('#chat-messages'), warm = window.__warm;
    return document.getElementById('page-chat').classList.contains('active')
        && warm.els.every(el => el.isConnected && el.parentElement === feed && el.hasAttribute('data-laid')); }"""
# What the witness saw and where things stand now, read without touching a mark (the witness stays armed through both
# cases): the same sampled elements and the same passage row.
COLLECT = """() => {
    const feed = document.querySelector('#chat-messages'), warm = window.__warm;
    return { width: feed.clientWidth, scrollTop: feed.scrollTop, rows: [...feed.children].length,
        still: warm.els.map(el => ({ connected: el.isConnected && el.parentElement === feed, laid: el.hasAttribute('data-laid') })),
        heights: warm.els.map(el => el.getBoundingClientRect().height),
        passageTop: warm.passageEl.getBoundingClientRect().top,
        passageGone: !(warm.passageEl.isConnected && warm.passageEl.parentElement === feed),
        readingGone: !(warm.readingEl.isConnected && warm.readingEl.parentElement === feed && warm.word.text.isConnected),
        wordTop: warm.word.text.isConnected ? window.__wordTop(warm.word) : null,
        readingTop: warm.readingEl.getBoundingClientRect().top - feed.getBoundingClientRect().top,
        marks: warm.marks, writes: warm.writes, widths: [...warm.widths], sample: warm.sample, passage: warm.passage };
}"""
# Every row asleep keeps its own size at the width it now sleeps at, read in one batch (the module's own rule).
SIZES = """() => {
    const feed = document.querySelector('#chat-messages');
    window.__warm.observer.disconnect();
    const asleep = [...feed.children].filter(row => row.hasAttribute('data-laid'));
    const kept = asleep.map(row => row.getBoundingClientRect().height);
    asleep.forEach(row => row.removeAttribute('data-laid'));
    const own = asleep.map(row => row.getBoundingClientRect().height);
    asleep.forEach(row => row.setAttribute('data-laid', ''));
    return { asleep: asleep.length, rows: [...feed.children].length,
        resized: kept.filter((height, index) => Math.abs(height - own[index]) > 0.5).length };
}"""


def test_warm_settings_return_keeps_measured_offscreen_rows_and_a_width_change_lays_them_out(sleep_ui, tmp_path):
    page = seed_page(sleep_ui, 1100, 750)
    start = datetime(2026, 10, 19, 15, 20, tzinfo=timezone.utc)
    rows = [{'role': 'user', 'chat_id': 1, 'text': f'Reading row {i:04d}. ' + 'Some words to read. ' * (10 + (i * 37) % 40),
             'ts': (start + timedelta(minutes=i)).isoformat(), 'row_address': f'warm-row-{i}',
             'history_id': f'chat:{i}', 'history_position': {'source': 'chat', 'offset': i}} for i in range(130)]
    # A complete, unchanged history: no gap control for the reader to dismiss during the return.
    upper = {'chat': len(rows), 'progress': 0}
    spans = {key: {'chain': 'dialog', 'from': 0, 'to': end, 'gaps': []} for key, end in upper.items()}
    history = {'messages': rows, 'profile_scope': setup_browser.PREVIEW_SCOPE, 'has_more': False,
               'window': {'complete': True, 'truncated_by': []},
               'coverage': {'v': 1, 'view': 'warm-main', 'upper': upper, 'spans': spans}}
    page.route('**/api/chat/history*', lambda route: route.fulfill(json=history))
    facts = {'engine': sleep_ui['engine']}
    try:
        page.goto(sleep_ui['url'] + '/')
        page.wait_for_selector('#chat-input', state='attached')
        page.wait_for_function("document.querySelectorAll('#chat-messages > *').length > 120")
        rest(page)
        page.evaluate(READ_MID)
        rest(page)
        facts['armed'] = armed = page.evaluate(ARM_WITNESS)
        assert armed['ok'], ('mid-history, the rows far above sleep and a passage is being read', facts)

        # The same unchanged width: Main behind Settings, then back.
        open_nav(page, 'settings')
        open_nav(page, 'chat')
        page.wait_for_function(SAMPLE_ASLEEP, timeout=10_000)
        rest(page)
        facts['return'] = returned = page.evaluate(COLLECT)
        assert not returned['marks'], ('no measured offscreen row lost data-laid at any moment of the warm return', facts)
        assert not returned['writes'], ('the return adds, removes or rewrites no row', facts)
        assert all(row['connected'] and row['laid'] for row in returned['still']), (
            'the same rows, still asleep, far above the passage', facts)
        assert returned['width'] == armed['width'] and all(width in (armed['width'], 0) for width in returned['widths']), (
            'the return is a same-width one: the feed never had another width', facts)
        assert abs(returned['scrollTop'] - armed['scrollTop']) <= 1 and not returned['passageGone'], (
            'the reader keeps its place: the scroll is where it was', facts)
        assert abs(returned['passageTop'] - armed['passageTop']) <= 1, ('the passage being read stays where it was', facts)
        assert not returned['readingGone'] and abs(returned['wordTop'] - armed['wordTop']) <= 1, (
            'the words read stay where they were', facts)

        # One genuine layout change: a window jump to a narrower width, the reader still in history.
        page.set_viewport_size({'width': 1000, 'height': 750})
        page.wait_for_function("() => document.querySelector('#chat-messages').clientWidth !== window.__warm.width",
                               timeout=10_000)
        page.wait_for_function('() => window.__warm.marks.length > 0', timeout=10_000)
        page.wait_for_function(SAMPLE_ASLEEP, timeout=10_000)
        rest(page)
        facts['change'] = change = page.evaluate(COLLECT)
        assert change['width'] != armed['width'], ('the window jump really changed the feed width', facts)
        assert set(armed['sample']) == set(change['marks']), ('a genuine width change wakes every measured row', facts)
        assert all(row['connected'] and row['laid'] for row in change['still']), (
            'far from the view, the rows sleep again at the new width', facts)
        relaid = [abs(now - was) for now, was in zip(change['heights'], armed['heights'])]
        assert sum(1 for moved in relaid if moved > 0.5) >= 3, (
            'measured again at the new width, the far rows took other sizes', facts)
        # A width wraps every row anew, the message read too: its own top moves by whatever wrapped above the words read,
        # and the words read stay where they were seen (DESIGN "Resizing"; ARCHITECTURE §3.1 "Reading position").
        assert not change['readingGone'] and abs(change['wordTop'] - returned['wordTop']) <= 2, (
            'one window jump keeps the words being read where they were', facts)
        assert not change['writes'], ('the jump rewrites no row', facts)

        facts['sizes'] = page.evaluate(SIZES)
        assert facts['sizes']['resized'] == 0, ('every row asleep keeps its own size', facts)
    finally:
        save_evidence(tmp_path, f'warm-settings-return-{sleep_ui["engine"]}', facts)
        print(json.dumps(facts))
        page.close()
