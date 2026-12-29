"""Small text that wraps reads at the scale's leading; compact one-line controls keep theirs (DESIGN "Type scale").

The wrapping cases come two ways, both in the real page with the product's own sheets: the issue's named captions are
built from their tag, classes and a long sample text in a narrow column (CAPTIONS); a chart's data disclosure, a
widget's code-sample caption and a continued work's earlier-episode heading are painted by their product renderers.
The product root states no leading, and each one-line control is held to the leading its context must have, not to
whatever the page hands down. The one-line controls are measured where their own renderers put them (a delivered
file card, the Files list, Skills Browse, first-run setup's starter list, the room's bar and its search, a work card's
phase chip, a Kanban card, the consciousness Shade's wake list): each stays on one line, at its context's leading or
the one its rule states, and its content box is one line tall, or its box is its designed control height. Small text
its context already leads looser than the scale (a delivered file card's meta, a wake's result) keeps that leading. Uses the real UI on a static-server fixture; never starts the runtime or reads live data."""
from __future__ import annotations

import json
import re

import pytest

from tests import test_subscription_setup_browser as setup_browser
from tests.test_design_system_gate_browser import save_evidence, seed_page, settle

subscription_ui = setup_browser.subscription_ui
pytestmark = [pytest.mark.ui_browser]

WEB = setup_browser.WEB

# Each caption as its renderer composes it: its own classes, the role it shares an element with (a `.ui-status`, a
# `.ui-field`) and the parent whose leading it sits in, where that matters.
CAPTIONS = [
    ('.voice-offer-note', 'p', ''), ('.skills-browse-status.ui-status', 'p', ''), ('.updates-branch', 'div', ''),
    ('.updates-empty', 'p', ''), ('.room-archive-files', 'div', ''),
    ('.available-subagent-purpose.ui-field', 'label', ''),
    ('.files-preview-meta', 'div', ''), ('.skills-load-error', 'div', ''),
]
LAYOUT = """async (captions) => {
    const holder = document.createElement('div');
    holder.style.cssText = 'position:absolute; inset-inline-start:0; top:0; width:170px; visibility:hidden';
    document.body.append(holder);
    const fact = (node, words, rule) => {
        const range = document.createRange();
        range.selectNodeContents(words);
        const style = getComputedStyle(node);
        return { rule, size: parseFloat(style.fontSize), leading: style.lineHeight,
            lines: new Set([...range.getClientRects()].map((r) => Math.round(r.top))).size };
    };
    const facts = captions.map(([classes, tag, parent]) => {
        const outer = document.createElement('div');
        if (parent) outer.className = parent;
        const node = document.createElement(tag);
        node.className = classes.split('.').filter(Boolean).join(' ');
        const words = document.createTextNode('A long caption with several words at the reader chosen size, in a narrow column. '.repeat(2));
        node.append(words);
        outer.append(node);
        holder.append(outer);
        const measured = fact(node, words, classes);
        outer.remove();
        return measured;
    });
    // A declarative chart's data disclosure carries its author's descriptive name (widget_render.js).
    const { renderComponent } = await import('/static/modules/widget_render.js');
    const card = document.createElement('section');
    card.className = 'widgets-card-body';
    card.style.width = '220px';
    holder.append(card);
    card.innerHTML = renderComponent({}, { type: 'chart', aria_label: 'Daily completion time for scheduled tasks by project and model' },
        { state: {}, visibleKeys: new Set() }, 'components.0');
    const summary = card.querySelector('summary');
    facts.push(fact(summary, summary, '.widget-chart-data > summary'));
    // A code sample's caption, its author's words (widget_render.js), in a 230 px widget.
    card.style.width = '230px';
    card.innerHTML = renderComponent({}, { type: 'code', label: 'Configuration used for the scheduled weekly status report',
        text: 'report = weekly' }, { state: {}, visibleKeys: new Set() }, 'components.0');
    const label = card.querySelector('.widget-code-label');
    facts.push(fact(label, label, '.widget-code-label'));
    // A continued work's earlier episode: its heading joins name, time, outcome, cause and closing sentence
    // (task_episodes.js), in a 290 px task card.
    const { createTaskEpisodes } = await import('/static/modules/task_episodes.js');
    const work = (id, name) => { const root = document.createElement('div'); root.className = 'chat-live-card';
        root.dataset.expanded = '1'; root.style.width = '290px';
        const titleEl = document.createElement('span'), history = document.createElement('div');
        history.className = 'chat-live-episode-history'; root.append(titleEl, history); holder.append(root);
        return { groupId: id, root, titleEl, episodeHistoryEl: history, suggestedName: name }; };
    const first = work('prior', 'Review weekly reports'), next = work('next', 'Continue: Review weekly reports');
    createTaskEpisodes({ records: new Map([['prior', first], ['next', next]]), reanchor: () => false, activity: () => null })
        .note(first, { status: 'failed', system_type: 'task_summary', ts: '2026-10-12T19:45:00Z',
            wake_summary: 'Reviewed the first three reports before the remaining files arrived.', started_at: '2026-10-10T17:00:00Z',
            terminal_time: { source: 'unknown', occurred_at: null }, continued_by: { state: 'admitted', successor_task_id: 'next' } });
    const heading = [...holder.querySelectorAll('.chat-episode-history > summary')].at(-1);
    facts.push(fact(heading, heading, '.chat-episode-history > summary'));
    holder.remove();
    return facts;
}"""


@pytest.fixture(params=['webkit', 'chromium'])
def leading_ui(request, monkeypatch):
    monkeypatch.setenv('OUROBOROS_UI_BROWSER_ENGINE', request.param)
    ui = request.getfixturevalue('subscription_ui')
    ui['engine'] = request.param
    return ui


def test_wrapping_small_text_takes_the_meta_leading(leading_ui, tmp_path):
    page = seed_page(leading_ui, 1230, 838)
    facts = []
    try:
        page.goto(leading_ui['url'] + '/')
        page.wait_for_selector('#chat-input', state='attached')
        settle(page)
        facts = page.evaluate(LAYOUT, CAPTIONS)
    finally:
        save_evidence(tmp_path, f'small-text-leading-{leading_ui["engine"]}', facts)
        page.close()
    rules = {fact['rule'] for fact in facts}
    assert {'.widget-chart-data > summary', '.widget-code-label', '.chat-episode-history > summary'} <= rules, facts
    for caption in facts:
        assert caption['size'] == 12 and caption['lines'] >= 2, ('the case: small text that wraps', caption)
        assert caption['leading'].endswith('px') and float(caption['leading'][:-2]) == pytest.approx(12 * 1.35, abs=0.05), (
            'its lines at the scale leading', caption)


# One control, where its renderer put it: its lines, the leading it states and the one it would take from its context,
# and how tall its box is against one line of its own text (an inline-block line of the same font at its leading) with
# its padding and border, or against its designed control height.
CONTROL = """(selector) => {
    const el = [...document.querySelectorAll(selector)].find((n) => n.getClientRects().length && n.offsetHeight);
    if (!el) return null;
    const style = getComputedStyle(el);
    // Its words' lines: the text nodes' boxes (a glyph beside the words is not a line of its own).
    const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT), tops = new Set();
    for (let node = walker.nextNode(); node; node = walker.nextNode()) {
        if (!node.textContent.trim()) continue;
        const range = document.createRange();
        range.selectNodeContents(node);
        [...range.getClientRects()].filter((r) => r.width > 0).forEach((r) => tops.add(Math.round(r.bottom)));
    }
    const lines = tops.size;
    const stated = el.style.lineHeight;
    el.style.lineHeight = 'inherit';
    const context = getComputedStyle(el).lineHeight;
    el.style.lineHeight = stated;
    const ref = document.createElement('span');
    ref.textContent = 'Ag';
    Object.assign(ref.style, { display: 'inline-block', position: 'absolute', visibility: 'hidden', padding: '0', border: '0',
        margin: '0', fontFamily: style.fontFamily, fontSize: style.fontSize, fontWeight: style.fontWeight, lineHeight: style.lineHeight });
    el.parentElement.append(ref);
    const line = ref.getBoundingClientRect().height;
    ref.remove();
    const box = el.getBoundingClientRect(), px = (v) => parseFloat(v) || 0;
    return { display: style.display, leading: style.lineHeight, context, lines, height: box.height, line,
        content: box.height - px(style.paddingTop) - px(style.paddingBottom) - px(style.borderTopWidth) - px(style.borderBottomWidth),
        control: style.getPropertyValue('--control-h').trim() };
}"""
FILE_CARD = """async () => { const { createChatMedia } = await import('/static/modules/chat_media.js');
    const activity = await import('/static/modules/chat_activity.js');
    const media = createChatMedia({ ...activity, durableChatMediaUrl: () => '', insertMessageNode: () => {} });
    const file = media.buildDocumentBubble({ filename: 'Review sample.txt', mime: 'text/plain', size_bytes: 1024,
        file_base64: 'QQ==', ts: '2026-11-22T12:30:00Z' });
    const note = media.buildDocumentBubble({ role: 'user', source: 'telegram', sender_label: 'Ana', filename: 'Sample.txt',
        file_base64: 'QQ==', mime: 'text/plain', ts: '2026-11-22T12:31:00Z' });
    file.id = 'leading-file'; note.id = 'leading-note';
    document.querySelector('#chat-messages').append(file, note);
    // A work card's working phase chip, painted by its own renderer (task_phase_chip.js).
    const { paintTaskPhase, taskActivityPresentation } = await import('/static/modules/task_phase_chip.js');
    const live = document.createElement('div');
    live.id = 'leading-work';
    live.className = 'chat-live-card';
    live.innerHTML = '<div class="chat-live-head"><span class="chat-live-phase"></span></div>';
    document.querySelector('#chat-messages').append(live);
    paintTaskPhase(live.querySelector('.chat-live-phase'), taskActivityPresentation({ phase: 'working' }));
    // A movable Kanban card from the widget renderer: its words wrap, its "Move to" label is one line.
    const { renderComponent } = await import('/static/modules/widget_render.js');
    const board = document.createElement('section');
    board.id = 'leading-kanban'; board.className = 'widgets-card-body'; board.style.width = '310px';
    board.innerHTML = renderComponent({}, { type: 'kanban', columns: [{ id: 'a', label: 'In progress' }, { id: 'b', label: 'Done' }],
        cards: [{ id: '1', column: 'a', label: 'Review new entries before the next planning meeting' }], on_move: { route: 'move' } },
        { state: {}, pendingActions: new Set(), componentState: {}, visibleKeys: new Set() }, 'components.0');
    document.querySelector('#chat-messages').append(board); }"""
# Controls that keep the leading of where they stand (their rule states `inherit`, or none, as the find count's), each
# with the leading that context must give: the page's `normal`, or 18px (1.5 of 12 px) where the message body or the
# wake row leads looser than the scale.
OWN_CONTEXT = {'#chat-status': 'normal', '#leading-file .chat-file-more': '18px', '#leading-file .msg-time': 'normal',
               '#leading-note .sender': 'normal', '#files-list .files-entry-meta': 'normal',
               '#page-settings .skills-read-more': 'normal', '.skills-starter-bulk button': 'normal',
               '#page-chat .chat-find-count': 'normal', '#leading-file .chat-file-meta': '18px',
               '.cx-shade .cx-wake-outcome': '18px'}
# The product root states no leading (static test_the_product_root_states_no_leading): read on every page measured.
ROOTS = "() => [getComputedStyle(document.documentElement).lineHeight, getComputedStyle(document.body).lineHeight]"
# Controls with a designed height of their own (the shared control's size token).
DESIGNED = {'#page-settings .filter-chip', '.btn.btn-sm'}
# Controls whose leading is a stated value, not their context's: the working phase chip at the scale's (its rule says
# so where it sets the size), and the Kanban card's one-line "Move to" label at the normal leading it had before its
# card's words took the scale (an `inherit` there would now hand it the card's).
STATES = {'#leading-work .chat-live-phase': f'{12 * 1.35:g}px', '#leading-kanban .widget-kanban-move': 'normal'}
STATED = """(selectors) => Object.fromEntries(selectors.map((s) => { const n = document.querySelector(s);
    if (!n) return [s, null];
    const v = getComputedStyle(n).lineHeight;  // WebKit reports 16.200001px for the scale
    return [s, v.endsWith('px') ? `${Math.round(parseFloat(v) * 100) / 100}px` : v]; }))"""


WAKES_PAGE = """<!doctype html><html data-theme="dark" data-layout="docked"><head><meta charset="UTF-8">
    <link rel="stylesheet" href="/static/ui.css"><link rel="stylesheet" href="/static/style.css">
    <link rel="stylesheet" href="/static/room_work.css"><link rel="stylesheet" href="/static/consciousness.css">
    <style>body{display:block;margin:0}#bar{position:relative}</style></head>
    <body><header id="bar" class="chat-page-header app-page-bar"><div class="app-page-title-block">Main</div></header></body></html>"""
WAKES = """async () => { const { normalizeConsciousness } = await import('/static/modules/consciousness_api.js');
    const { createConsciousnessStatus } = await import('/static/modules/consciousness_status.js');
    const raw = { enabled: true, status: 'sleeping', detail: 'Sleeping until 14:20.', recent_wakes: [{ task_id: 'own-0',
        cause: 'own', phase: 'done', summary: 'Read the weekly report and kept the notes that matter.',
        started_at: '2027-01-15T10:00:00Z' }] };
    window.cx = createConsciousnessStatus({ bar: document.querySelector('#bar'), read: async () => normalizeConsciousness(raw) });
    cx.update({ bg_consciousness_enabled: true, bg_consciousness_state: raw }); }"""


def _controls(page, selectors):
    return {selector: page.evaluate(CONTROL, selector) for selector in selectors}


def test_one_line_controls_keep_their_boxes_where_they_stand(leading_ui, tmp_path):
    """A one-line control stays on one line, at the leading of its context (or the one its rule states), and its
    content box (its box less its own padding and border) is exactly one line of its text tall, or its whole box is its
    designed control height: a taller or shorter line box, a forced height or another leading fails here. The padding
    and border themselves are not checked: they come from rules this check does not judge."""
    engine = leading_ui['engine']
    facts, stated, roots = {}, {}, {}
    page = seed_page(leading_ui, 1230, 838, touch=False)
    catalog = json.loads((WEB / 'tests/fixtures/skills_v4/skill_catalog.json').read_text(encoding='utf-8'))
    catalog['items'][0]['description'] = 'Two readable lines and a longer description the reader can open for details. ' * 8
    page.route('**/api/skill-catalog*', lambda route: route.fulfill(json=catalog))
    page.route('**/api/chat/search?*', lambda route: route.fulfill(json={'candidates': [], 'next_cursor': None,
                                                                         'has_more': False, 'searched': {'beginning': True}}))
    try:
        page.goto(leading_ui['url'] + '/')
        page.wait_for_selector('#chat-input', state='attached')
        settle(page)
        page.evaluate(FILE_CARD)
        page.keyboard.press('ControlOrMeta+f')
        page.wait_for_selector('#page-chat .chat-find:not([hidden])')
        page.locator('#page-chat .chat-find-input').fill('reeds')
        page.wait_for_selector('#page-chat .chat-find-count')
        facts.update(_controls(page, ['#chat-status', '#leading-file .chat-file-more', '#leading-file .chat-file-meta',
                                      '#leading-file .msg-time', '#leading-note .sender', '#page-chat .chat-find-count',
                                      '#leading-work .chat-live-phase', '#leading-kanban .widget-kanban-move > span']))
        stated.update(page.evaluate(STATED, list(STATES)))
        roots['main'] = page.evaluate(ROOTS)
        page.keyboard.press('Escape')
        page.locator('[data-nav-page="files"]').first.click()
        page.wait_for_selector('#files-list .files-entry-meta')
        facts.update(_controls(page, ['#files-list .files-entry-meta']))
        page.evaluate("window.dispatchEvent(new CustomEvent('ouro:open-skills', {detail: {query: ''}}))")
        page.wait_for_selector('#page-settings .skills-read-more')
        facts.update(_controls(page, ['#page-settings .skills-read-more', '#page-settings .filter-chip', '.btn.btn-sm']))
        page.close()
        # First-run setup's starter list, in the setup page's own sheets (onboarding_template.html).
        page = leading_ui['new_page'](viewport={'width': 1230, 'height': 838}, has_touch=False)
        html = (WEB / 'onboarding_template.html').read_text(encoding='utf-8').replace('/onboarding/static/', '/static/')
        html = re.sub(r'<script[^>]*>.*?</script>', lambda m: m[0] if 'theme.js' in m[0] else '', html, flags=re.S)
        page.route('**/leading-setup', lambda route: route.fulfill(content_type='text/html', body=html))
        page.goto(leading_ui['url'] + '/leading-setup')
        page.evaluate("""async () => { const { createStarterSkillsStep } = await import('/static/modules/onboarding_starter_skills.js');
            const step = createStarterSkillsStep({ read: async () => (await fetch('/static/tests/fixtures/skills_v4/onboarding_starter_skills.json')).json() });
            await step.loading;
            document.querySelector('#root').innerHTML = '<main class="wizard-shell"><section class="wizard-content">' + step.html({}) + '</section></main>';
            step.mount(document.querySelector('[data-starter-skills]')); }""")
        page.wait_for_selector('.skills-starter-bulk button')
        facts.update(_controls(page, ['.skills-starter-bulk button']))
        roots['setup'] = page.evaluate(ROOTS)
        page.close()
        # The consciousness Shade's wake list in a wide window, as its own renderer lays it (one line a wake).
        page = leading_ui['new_page'](viewport={'width': 1280, 'height': 844}, has_touch=False)
        page.route('**/leading-wakes', lambda route: route.fulfill(content_type='text/html', body=WAKES_PAGE))
        page.goto(leading_ui['url'] + '/leading-wakes')
        page.evaluate(WAKES)
        page.locator('.cx-chip').click()
        page.wait_for_selector('.cx-shade .cx-wake-outcome')
        facts.update(_controls(page, ['.cx-shade .cx-wake-outcome']))
        roots['wakes'] = page.evaluate(ROOTS)
    finally:
        save_evidence(tmp_path, f'one-line-controls-{engine}', {'facts': facts, 'stated': stated, 'roots': roots})
        page.close()
    assert roots and all(pair == ['normal', 'normal'] for pair in roots.values()), ('the root states no leading', roots)
    for selector, leading in STATES.items():
        assert stated.get(selector) == leading, ('the leading it states', selector, stated)
    missing = [selector for selector, fact in facts.items() if fact is None]
    assert not missing, ('the case: each control where its renderer put it', missing, facts)
    for selector, fact in facts.items():
        assert fact['lines'] == 1, ('one line', selector, fact)
        if selector in OWN_CONTEXT:
            expected = OWN_CONTEXT[selector]
            leading = fact['leading'] if fact['leading'] == 'normal' else f"{round(float(fact['leading'][:-2]), 2):g}px"
            assert fact['leading'] == fact['context'] and leading == expected, ("its context's leading", selector, expected, fact)
        if selector in DESIGNED:
            assert fact['height'] == pytest.approx(float(fact['control'].removesuffix('px')), abs=0.5), (
                'its designed control height', selector, fact)
        elif fact['display'] != 'inline':
            assert fact['content'] == pytest.approx(fact['line'], abs=0.5), ('as tall as its one line', selector, fact)
