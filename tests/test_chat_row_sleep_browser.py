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
The feed has no engine scroll anchoring (style.css): in every check the reading owner alone holds the passage.
Uses the static-server fixtures; never starts the runtime or reads live data."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from tests import test_subscription_setup_browser as setup_browser
from tests.test_design_system_gate_browser import rest, save_evidence, seed_page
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
