"""Small text that wraps reads at the scale's leading; compact one-line controls keep theirs (DESIGN "Type scale").

The issue's named captions are laid out in the real page with the product's own sheets, in a column narrow enough to
wrap them, beside a chart whose descriptive name makes its data disclosure wrap. The one-line controls are measured
where their own renderers put them (a delivered file card, the Files list, Skills Browse, first-run setup's starter
list, the room's bar and its search, the consciousness Shade's wake list): each stays on one line, states its
context's leading, and is as tall as that one line (with its own padding and border) or as its designed control
height. Small text its context already leads looser than the scale (a delivered file card's meta, a wake's result)
keeps that leading. Uses the real UI on a static-server fixture; never starts the runtime or reads live data."""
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
    assert [fact['rule'] for fact in facts][-1] == '.widget-chart-data > summary', facts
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
    document.querySelector('#chat-messages').append(file, note); }"""
# Controls stated `inherit` in their own rule: they keep the leading of where they stand.
OWN_CONTEXT = {'#chat-status', '#leading-file .chat-file-more', '#leading-file .msg-time', '#leading-note .sender',
               '#files-list .files-entry-meta', '#page-skills .skills-read-more', '.skills-starter-bulk button',
               # Small text led looser than the scale where it stands keeps that leading (the message's, the wake row's).
               '#leading-file .chat-file-meta', '.cx-shade .cx-wake-outcome'}
# Controls with a designed height of their own (the shared control's size token).
DESIGNED = {'#page-skills .filter-chip', '.btn.btn-sm'}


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
    """A one-line control's box is its one line (plus its own padding and border), or its designed control height,
    at the leading of its context: a control that grows, shrinks or takes another leading fails here."""
    engine = leading_ui['engine']
    facts = {}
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
                                      '#leading-file .msg-time',
                                      '#leading-note .sender', '#page-chat .chat-find-count']))
        page.keyboard.press('Escape')
        page.locator('[data-nav-page="files"]').first.click()
        page.wait_for_selector('#files-list .files-entry-meta')
        facts.update(_controls(page, ['#files-list .files-entry-meta']))
        page.evaluate("window.dispatchEvent(new CustomEvent('ouro:open-skills', {detail: {query: ''}}))")
        page.wait_for_selector('#page-skills .skills-read-more')
        facts.update(_controls(page, ['#page-skills .skills-read-more', '#page-skills .filter-chip', '.btn.btn-sm']))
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
        page.close()
        # The consciousness Shade's wake list in a wide window, as its own renderer lays it (one line a wake).
        page = leading_ui['new_page'](viewport={'width': 1280, 'height': 844}, has_touch=False)
        page.route('**/leading-wakes', lambda route: route.fulfill(content_type='text/html', body=WAKES_PAGE))
        page.goto(leading_ui['url'] + '/leading-wakes')
        page.evaluate(WAKES)
        page.locator('.cx-chip').click()
        page.wait_for_selector('.cx-shade .cx-wake-outcome')
        facts.update(_controls(page, ['.cx-shade .cx-wake-outcome']))
    finally:
        save_evidence(tmp_path, f'one-line-controls-{engine}', facts)
        page.close()
    missing = [selector for selector, fact in facts.items() if fact is None]
    assert not missing, ('the case: each control where its renderer put it', missing, facts)
    for selector, fact in facts.items():
        assert fact['lines'] == 1, ('one line', selector, fact)
        if selector in OWN_CONTEXT:
            assert fact['leading'] == fact['context'], ("its context's leading", selector, fact)
        if selector in DESIGNED:
            assert fact['height'] == pytest.approx(float(fact['control'].removesuffix('px')), abs=0.5), (
                'its designed control height', selector, fact)
        elif fact['display'] != 'inline':
            assert fact['content'] == pytest.approx(fact['line'], abs=0.5), ('as tall as its one line', selector, fact)
