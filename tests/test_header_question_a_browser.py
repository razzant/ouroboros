"""The owner's selected composition A (19.10) on the real SPA: question cards and page bars.

Real documents and modules over the existing static-server fixture and synthetic API rows; no runtime starts and no
live data is read. Chromium and WebKit: WebKit takes `chat_input_sizing.js`'s measured path, Chromium the engine's
content sizing, so the answer's growth is proven on both. The macOS band is the launcher's own two writes
(`data-window-chrome`, `--window-chrome-top`); the native drag itself is not exercised here.
"""
from __future__ import annotations

import json
from urllib.parse import parse_qs, urlparse

import pytest

from tests import test_subscription_setup_browser as setup_browser
from tests._shared import answer_projects
from tests.settings_section_helpers import open_extensions

subscription_ui = setup_browser.subscription_ui
pytestmark = [pytest.mark.ui_browser]


@pytest.fixture(params=['chromium', 'webkit'])
def engine_ui(request, monkeypatch):
    # The fixture launches the engine named before it starts (as the design-system gate does).
    monkeypatch.setenv('OUROBOROS_UI_BROWSER_ENGINE', request.param)
    ui = request.getfixturevalue('subscription_ui')
    ui['engine'] = request.param
    return ui

PROJECT = {'id': 'proj-sound', 'name': 'Notifications and settings: a quiet sound kept after the macOS app update',
           'chat_id': 42, 'lifecycle': 'active', 'visible_revision': 0}
FACTS = 'Asked by task c7845ef5, started by your message of 2026-10-19 12:10 UTC; your last message in this chat: unknown.'
BLOCK = {'quiz_id': 'q-sound', 'state': 'open', 'asked_at': '2026-10-19T15:18:00Z', 'host_facts': FACTS,
         'question': 'Which switch do you turn off when the sound keeps playing: **Sound in Settings → Appearance**, '
                     'or **the Ouroboros sound in the macOS Notifications settings**? Your own words are welcome.',
         'options': [], 'option_details': [],
         'assumption': 'Checking both paths without test sounds and without changing your settings.'}


def _pointer(block):
    return {'role': 'system', 'system_type': 'project_question_pointer', 'task_id': 'task-sound',
            'quiz_id': block['quiz_id'], 'quiz_state': block['state'], 'project_id': PROJECT['id'],
            'project_name': PROJECT['name'], 'project_chat_id': 42, 'chat_id': 1, 'ts': block['asked_at'],
            **{key: block[key] for key in ('question', 'options', 'option_details', 'assumption', 'host_facts')}}


def _seed(page):
    page.route('**/api/projects', lambda r: r.fulfill(json={'projects': [PROJECT]}))
    page.route('**/api/projects?id=*', lambda r: answer_projects(r, [PROJECT]))
    page.route('**/api/state', lambda r: r.fulfill(json={
        'sha': 'browser-fixture', 'supervisor_ready': True, 'active_chat_activities': [], 'projects': [PROJECT],
        'project_chat_ids': [42], 'current_questions': [_pointer(BLOCK)], 'current_questions_complete': True,
        'main_attention': [], 'main_attention_complete': True}))

    def history(route):
        chat = parse_qs(urlparse(route.request.url).query).get('chat_id', ['1'])[0]
        own = {'role': 'assistant', 'msg_type': 'quiz', 'task_id': 'task-sound', 'chat_id': 42, 'ts': BLOCK['asked_at'],
               'text': BLOCK['question'], 'quiz': {k: v for k, v in BLOCK.items() if k != 'question'}}
        rows = [own] if chat == '42' else [_pointer(BLOCK)]
        route.fulfill(json={'messages': rows, 'progress': [], 'has_more': False, 'page_cursor': 'recent',
                            'profile_scope': setup_browser.PREVIEW_SCOPE})
    page.route('**/api/chat/history*', history)
    page.route('**/api/tasks/task-sound', lambda r: r.fulfill(json={
        'task_id': 'task-sound', 'project_id': PROJECT['id'], 'owner_quiz': {BLOCK['quiz_id']: BLOCK},
        'question_rooms': {BLOCK['quiz_id']: {'state': 'known', 'chat_id': 42, 'project_id': PROJECT['id']}}}))
    page.route('**/api/files/list*', lambda r: r.fulfill(json={
        'path': '.', 'parent_path': '.', 'breadcrumb': [{'name': '/Users/owner', 'path': '.'}],
        'entries': [{'name': 'notes.md', 'path': 'notes.md', 'type': 'file', 'size': 50}]}))
    page.route('**/api/extensions', lambda r: r.fulfill(json={'skills': [dict(
        name='gate_skill', description='An installed skill.', enabled=True, loaded=True, review_status='pass',
        review_gate='pass', source='self_authored', tools=['gate_tool'])], 'live': {}}))
    page.route('**/api/widgets', lambda r: r.fulfill(json={'ui_tabs': [dict(
        skill='gate_skill', tab_id='radar', title='Release radar', render={'kind': 'declarative', 'schema_version': 1,
        'components': [{'type': 'metric', 'label': 'Processed', 'value': '42'}]})]}))


def _open(ui, width, height, theme=None, seed=None):
    page = ui['new_page'](viewport={'width': width, 'height': height}, has_touch=width < 720)
    page.set_default_timeout(10_000)
    if theme:  # the System theme under this OS appearance (no stored choice: an app frame has no storage)
        page.emulate_media(color_scheme=theme)
    (seed or _seed)(page)
    origin = urlparse(ui['url']).netloc
    page.route('**/*', lambda r: r.fallback() if urlparse(r.request.url).netloc == origin else r.abort())
    page.goto(ui['url'] + '/')
    page.wait_for_selector('#chat-input', state='attached')
    if theme:
        assert page.evaluate('document.documentElement.dataset.theme') == theme
    return page


def _band(page, top=52):
    # What launcher_window_chrome.py writes into an integrated document, measured; nothing else is simulated.
    page.evaluate("""top => { const root = document.documentElement; root.dataset.windowChrome = 'integrated';
        root.style.setProperty('--window-chrome-top', `${top}px`); root.style.setProperty('--window-chrome-start', '78px'); }""", top)


QUESTION_GEOMETRY = """() => {
    const box = el => { const r = el.getBoundingClientRect(); return {x: r.x, y: r.y, w: r.width, h: r.height, right: r.right, bottom: r.bottom, cy: r.y + r.height / 2}; };
    const bubble = document.querySelector('#chat-messages .chat-bubble.project-question');
    const card = bubble.querySelector('.chat-quiz-card');
    const head = card.querySelector('.chat-quiz-head');
    const wrapper = card.querySelector('.chat-quiz-comment-box');
    const frame = wrapper.querySelector('.chat-quiz-comment');
    // The bubble's last line is its time alone (owner, refined A 21.10): no host sentence beside it.
    const foot = bubble.querySelector(':scope > .msg-time');
    const capsule = bubble.querySelector('.chat-bubble-voice > .chat-quiz-project');
    return {voice: [...bubble.querySelector('.chat-bubble-voice').children].map(el => el.classList[0]),
        capsule: box(capsule), capsuleName: capsule.getAttribute('aria-label'), cardRight: box(card).right,
        head: box(head), centres: [...head.querySelectorAll('.chat-quiz-chip, .chat-quiz-status, .chat-quiz-close')].map(el => box(el).cy),
        headOrder: [...head.children].map(el => el.className),
        announcement: (() => { const el = head.querySelector(':scope > .chat-quiz-sending-announcement'), s = getComputedStyle(el);
            return {w: box(el).w, h: box(el).h, position: s.position, clip: s.clipPath, role: el.getAttribute('role')}; })(),
        toQuestion: box(card.querySelector('.chat-quiz-question')).y - box(bubble).y,
        frame: box(frame), wrapper: box(wrapper), send: box(wrapper.querySelector('.chat-quiz-send')),
        field: frame.getAttribute('aria-label'),
        parts: [...bubble.children].filter(el => !el.hidden).map(el => el.classList[0]), footText: foot.textContent.trim(),
        bubbleText: bubble.textContent.replace(/\\s+/g, ' '), factsAnywhere: !!bubble.querySelector('.chat-quiz-host-facts'),
        question: card.querySelector('.chat-quiz-question').textContent.replace(/\\s+/g, ' ').trim(),
        assumption: card.querySelector('.chat-quiz-assumption')?.textContent || '',
        clear: !!bubble.querySelector('.chat-quiz-clear'),
        bubble: box(bubble), footBox: box(foot), page: document.scrollingElement.scrollWidth - innerWidth};
}"""

# Every box in the Main question's bubble, keyed by its place in the tree.
BOXES = """() => {
    const bubble = document.querySelector('#chat-messages .chat-bubble.project-question');
    const key = (el) => { const path = []; for (let n = el; n !== bubble; n = n.parentElement) path.unshift(`${n.tagName}${[...n.parentElement.children].indexOf(n)}`); return path.join('/'); };
    return Object.fromEntries([bubble, ...bubble.querySelectorAll('*')].map((el) => { const r = el.getBoundingClientRect();
        return [el === bubble ? 'bubble' : key(el), [r.x, r.y, r.width, r.height].map((v) => Math.round(v * 100) / 100)]; }));
}"""

GROWTH = """async () => {
    const field = document.querySelector('#chat-messages .project-question-card .chat-quiz-comment');
    const frame = field, wrapper = field.closest('.chat-quiz-comment-box'), send = wrapper.querySelector('.chat-quiz-send');
    const settle = () => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
    const steps = [];
    field.focus();
    for (const lines of [0, 1, 2, 4, 12, 3, 1]) {
        field.value = Array.from({length: lines}, (_, i) => `answer line ${i + 1}`).join('\\n');
        field.dispatchEvent(new Event('input', {bubbles: true}));
        await settle();
        const f = frame.getBoundingClientRect(), s = send.getBoundingClientRect(), w = wrapper.getBoundingClientRect();
        steps.push({lines, height: Math.round(field.getBoundingClientRect().height), mode: field.dataset.sizing,
            scrolls: field.scrollHeight > field.clientHeight + 1,
            below: s.top >= f.bottom - 0.5, aligned: s.right <= w.right + 0.5});
    }
    return {steps, ring: getComputedStyle(frame).boxShadow};
}"""


# The anatomy holds in both themes: the dark voices change colours and the materials inside the answer, never a size.
@pytest.mark.parametrize('theme', ['light', 'dark'])
@pytest.mark.parametrize('width,height', [(1100, 750), (956, 801), (390, 844)])
def test_question_card_voice_line_one_row_head_answer_frame_and_foot(engine_ui, width, height, theme):
    engine = engine_ui['engine']
    page = _open(engine_ui, width, height, theme)
    try:
        page.locator('#chat-messages .project-question-card .chat-quiz-comment').wait_for()
        facts = page.evaluate(QUESTION_GEOMETRY)
        print(json.dumps({'question_a_geometry': facts, 'engine': engine, 'viewport': [width, height], 'theme': theme}))
        # Voice line: `Ouroboros` and the Project it comes from, one 28px row; the name gives way inside the card.
        assert facts['voice'] == ['sender', 'chat-live-project-card-btn'], facts
        assert round(facts['capsule']['h']) == 28 and facts['capsule']['right'] <= facts['cardRight'] + 0.5, facts
        assert facts['capsuleName'] == f"Open this question in {PROJECT['name']}", 'the accessible name stays whole'
        # Head: `[Question] ● status … ×`, one row, every item on one centre line. Its fourth child is the live
        # announcement a sending answer speaks through (DESIGN "Quiz card": "Its live announcement adds no line."):
        # out of the row's flow and clipped to nothing, so the row draws only the three.
        assert facts['headOrder'] == ['chat-quiz-chip', 'chat-quiz-status', 'chat-quiz-head-end',
                                      'chat-quiz-sending-announcement'], facts
        spoken = facts['announcement']
        assert spoken['role'] == 'status' and spoken['position'] == 'absolute', facts
        assert spoken['w'] <= 1 and spoken['h'] <= 1 and spoken['clip'] not in ('', 'none'), facts
        assert round(facts['head']['h']) == 28 and max(facts['centres']) - min(facts['centres']) <= 1, facts
        assert facts['toQuestion'] <= 92, 'two lines, not four, before the question'
        # Answer: the visible field owns its frame; Send is a separate trailing action row below it.
        assert facts['field'] == 'Your answer' and not facts['clear'], facts
        assert facts['frame']['right'] <= facts['wrapper']['right'] + 0.5
        assert facts['send']['y'] >= facts['frame']['bottom'] - 0.5
        assert facts['send']['right'] <= facts['wrapper']['right'] + 0.5, facts
        # Foot (owner, refined A 21.10): the time alone ends the bubble; the host's sentence is gone from the bubble,
        # and everything the card says (question, the owner's answer frame, the signature line) stays as it was.
        assert facts['parts'] == ['chat-bubble-voice', 'chat-quiz-card', 'msg-time'], facts
        assert facts['footText'] and FACTS not in facts['bubbleText'] and not facts['factsAnywhere'], facts
        assert facts['question'].startswith('Which switch do you turn off when the sound keeps playing'), facts
        assert facts['assumption'] == 'Continuing meanwhile: ' + BLOCK['assumption'], facts
        assert facts['footBox']['right'] <= facts['bubble']['right'] and facts['page'] <= 0, facts
        # The other theme repaints the same card in place and moves no box of it.
        boxes = page.evaluate(BOXES)
        for scheme in ('dark' if theme == 'light' else 'light', theme):
            page.emulate_media(color_scheme=scheme)
            page.wait_for_function('scheme => document.documentElement.dataset.theme === scheme', arg=scheme)
            moved = {key: [box, boxes.get(key)] for key, box in page.evaluate(BOXES).items() if box != boxes.get(key)}
            assert not moved and page.evaluate(QUESTION_GEOMETRY) == facts, (scheme, moved)
        growth = page.evaluate(GROWTH)
        print(json.dumps({'question_a_growth': growth, 'engine': engine}))
        heights = {step['lines']: step['height'] for step in growth['steps']}
        assert heights[0] == heights[1] <= heights[2], growth  # the visible field owns its padding; engines may fit two lines at rest
        assert heights[2] < heights[4] < heights[12], growth   # grows with its words
        assert heights[12] == 140 and growth['steps'][4]['scrolls'], growth  # to one cap, then scrolls
        assert growth['steps'][-1]['height'] == heights[1], 'and shrinks again'
        assert all(step['below'] and step['aligned'] for step in growth['steps']), growth
        assert growth['ring'] not in ('', 'none'), 'the frame wears the field focus idiom'
        setup_browser.capture(page, f'question-a-{engine}-{width}-{theme}')
        # The Project's own card, opened by its reference as tests/test_ui_result_browser.py presses it: the capsule
        # is in the bubble's voice line, so a locator inside the card finds none. The same head, no Project to name.
        pointer = page.locator('#chat-messages .project-question-card[data-quiz-id="q-sound"]')
        main_question = page.locator('#chat-messages .chat-bubble.project-question').filter(
            has=page.locator('.project-question-card[data-quiz-id="q-sound"]'))
        assert pointer.locator('.chat-quiz-project').count() == 0
        main_question.locator('.chat-bubble-voice > .chat-quiz-project').click()
        own = page.locator('#project-panel .chat-quiz-card[data-quiz-id="q-sound"]')
        own.wait_for()
        assert own.evaluate("el => [...el.querySelector('.chat-quiz-head').children].map(c => c.className)") == facts['headOrder']
        assert own.evaluate("el => el.closest('.chat-bubble').querySelector('.chat-bubble-voice')") is None
        assert own.evaluate("el => el.closest('.chat-bubble').textContent").count(FACTS) == 0
        assert own.evaluate("el => !!el.closest('.chat-bubble').querySelector(':scope > .msg-time')")
        own.evaluate("el => el.scrollIntoView({block: 'center'})")
        setup_browser.capture(page, f'question-a-project-{engine}-{width}-{theme}')
    finally:
        page.close()


SETTLED = {**BLOCK, 'quiz_id': 'q-settled', 'state': 'answered', 'answered_index': 1, 'recommended_index': 0,
           'options': ['A. Keep the quiet treatment', 'B. Use my own direction'],
           'option_details': ['One colour family inside the answer.', 'A distinct recorded answer, with readable detail.']}


def _seed_settled(page):
    """Main holds one question its own task asked, answered by the owner (history replays the settled card)."""
    _seed(page)
    page.unroute('**/api/chat/history*')
    page.route('**/api/chat/history*', lambda r: r.fulfill(json={'progress': [], 'has_more': False, 'page_cursor': 'recent',
                                                               'profile_scope': setup_browser.PREVIEW_SCOPE, 'messages': [{
        'role': 'assistant', 'msg_type': 'quiz', 'task_id': 'task-settled', 'chat_id': 1, 'ts': SETTLED['asked_at'],
        'text': SETTLED['question'], 'quiz': {k: v for k, v in SETTLED.items() if k != 'question'}}]}))


SETTLED_FACTS = """(card) => {
    const box = (el) => el.getBoundingClientRect();
    const head = card.querySelector('.chat-quiz-head');
    const centres = [...head.querySelectorAll('.chat-quiz-chip, .chat-quiz-status')].map((el) => box(el).y + box(el).height / 2);
    const chosen = card.querySelector('.chat-quiz-option.chosen');
    const cue = chosen.querySelector('.chat-quiz-option-chosen-cue');
    const parts = [...chosen.querySelectorAll('.chat-quiz-option-chosen-name, .chat-quiz-option-chosen-cue')];
    const kept = box(chosen).height, line = cue.getClientRects().length ? box(cue).height : 0;
    const places = parts.map((part) => [part, part.parentNode, part.nextSibling]);
    parts.forEach((part) => part.remove());
    const without = box(chosen).height;
    places.reverse().forEach(([part, parent, next]) => parent.insertBefore(part, next));
    // Where the drawn word's middle stands against the chosen card's top edge (inside its border).
    const edge = line ? box(cue).top + line / 2 - box(chosen).top - parseFloat(getComputedStyle(chosen).borderTopWidth) : null;
    return {status: card.querySelector('.chat-quiz-status-text').textContent, head: Math.round(box(head).height),
        spread: Math.max(...centres) - Math.min(...centres), parts: parts.length, kept, without, line, edge,
        shown: cue.getClientRects().length > 0};
}"""


@pytest.mark.parametrize('theme', ['light', 'dark'])
def test_a_settled_question_names_the_owners_choice_and_keeps_its_anatomy(engine_ui, theme):
    # The owner's recorded answer says `Your choice` in its accessible name in both themes; on dark the word also shows,
    # as a tab on the chosen card's top edge moving no line (DESIGN "Quiz card"), on white it is not drawn. Neither
    # takes room in the card. The head keeps its one row.
    page = _open(engine_ui, 956, 801, theme, _seed_settled)
    try:
        card = page.locator('#chat-messages .chat-quiz-card[data-quiz-id="q-settled"]')
        card.wait_for()
        facts = card.evaluate(SETTLED_FACTS)
        print(json.dumps({'question_settled': facts, 'engine': engine_ui['engine'], 'theme': theme}))
        assert facts['status'] == 'You answered' and facts['head'] == 28 and facts['spread'] <= 1, facts
        chosen, other = card.locator('.chat-quiz-option.chosen'), card.locator('.chat-quiz-option:not(.chosen)')
        assert chosen.count() == 1 and other.count() == 1 and facts['parts'] == 2, facts
        assert chosen.aria_snapshot().count('Your choice') == 1 and 'Your choice' not in other.aria_snapshot()
        if theme == 'dark':
            assert facts['shown'] and facts['line'] > 0 and abs(facts['edge']) <= 0.5, facts
        else:
            assert not facts['shown'] and facts['edge'] is None, facts
        assert facts['kept'] == facts['without'], facts
        setup_browser.capture(page, f'question-settled-{engine_ui["engine"]}-{theme}')
    finally:
        page.close()


TARGETS = """() => {
    const bubble = document.querySelector('#chat-messages .chat-bubble.project-question');
    const targets = {project: bubble.querySelector('.chat-bubble-voice > .chat-quiz-project'),
        close: bubble.querySelector('.chat-quiz-head .chat-quiz-close')};
    const touch = parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--touch-target-min'));
    // A target's own finger area: its box grown about its centre to the touch minimum each way. Every point of it,
    // every 2px across and 1px down, must land on that target.
    const report = {};
    for (const [name, el] of Object.entries(targets)) {
        const r = el.getBoundingClientRect(), w = Math.max(r.width, touch), h = Math.max(r.height, touch);
        const left = r.left + r.width / 2 - w / 2, top = r.top + r.height / 2 - h / 2;
        const missed = [];
        let points = 0;
        for (let y = top + 0.5; y < top + h; y += 1) for (let x = left + 0.5; x < left + w; x += 2) {
            const hit = document.elementFromPoint(x, y);
            points += 1;
            if (!hit || !el.contains(hit)) missed.push([x, y, hit ? hit.getAttribute('class') || hit.tagName : '']);
        }
        report[name] = {box: [r.left, r.top, r.right, r.bottom], points, missed: missed.length, first: missed.slice(0, 4)};
    }
    const words = targets.project.querySelector('.chat-live-project-name');
    return {coarse: matchMedia('(pointer: coarse)').matches, touch, enabled: !targets.close.disabled, report,
        cut: words.scrollWidth > words.clientWidth, gap: report.close.box[1] - report.project.box[3]};
}"""


@pytest.mark.parametrize('width,height', [(390, 844)])
def test_a_finger_keeps_the_project_reference_and_close_apart(engine_ui, width, height):
    # Under a finger the voice line's Project capsule and the head's × each keep the touch minimum, centred on
    # themselves, and neither takes a point of the other's: a low tap on the ↗ never closes the question. The long
    # name fills the capsule's row, the case where ↗ reaches furthest; the rows keep their height.
    engine = engine_ui['engine']
    page = _open(engine_ui, width, height)
    try:
        page.locator('#chat-messages .project-question-card .chat-quiz-comment').wait_for()
        facts = page.evaluate(TARGETS)
        print(json.dumps({'finger_targets': facts, 'engine': engine, 'viewport': [width, height]}))
        assert facts['coarse'] and facts['touch'] == 44 and facts['enabled'] and facts['cut'], facts
        assert facts['report']['project']['missed'] == 0 and facts['report']['close']['missed'] == 0, facts['report']
        assert facts['gap'] <= 10, 'the voice line and the head keep their spacing'
        setup_browser.capture(page, f'finger-targets-{engine}-{width}')
    finally:
        page.close()


BAR = """name => {
    const box = el => { const r = el.getBoundingClientRect(); return {x: r.x, y: r.y, h: r.height, bottom: r.bottom, cy: r.y + r.height / 2}; };
    const page = document.querySelector('#page-' + name), header = page.querySelector('.app-page-header');
    const lead = header.querySelector('.app-page-lead');
    const items = [...header.querySelectorAll('.app-page-lead [role=tab], .app-page-lead .files-crumb, .app-page-lead-title, .app-page-toolbar button')]
        .filter(el => el.getClientRects().length && getComputedStyle(el).visibility !== 'hidden' && getComputedStyle(el).clipPath !== 'inset(50%)');
    const hb = box(header);
    const hit = document.elementFromPoint(hb.x + header.clientWidth / 2, hb.bottom + 8);
    return {lead: !!lead?.children.length, attrs: [...header.attributes].map(a => a.name).filter(a => a.startsWith('data-')),
        height: hb.h, centres: items.map(el => Math.round(box(el).cy * 2) / 2), first: items[0] ? box(items[0]).x - hb.x : null,
        under: [...page.querySelectorAll('.app-page-tabs > *')].some(el => el.getClientRects().length && !el.closest('[hidden]')), hitsPage: !!hit && !hit.closest('.app-page-header'),
        display: getComputedStyle(header).display};
}"""


def _goto(page, name):
    if name == 'skills':
        open_extensions(page)  # through Settings' door: it has no place in the rail (owner 24.11)
    else:
        page.locator(f'[data-nav-page="{name}"]').click()
    page.locator(f'#page-{name}').wait_for(state='visible')
    page.evaluate('() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))')


def test_page_bars_hold_their_navigation_on_a_desk_and_keep_it_under_the_row_on_a_phone(engine_ui):
    engine = engine_ui['engine']
    page = _open(engine_ui, 1087, 801)
    try:
        extensions = page.locator('#page-skills')
        rail = extensions.get_by_role('navigation', name='Extensions')
        installed = rail.locator('[data-extensions-open="installed"]')
        refresh = extensions.locator('#skills-refresh')
        for name in ('skills', 'files'):
            _goto(page, name)
            bar = page.evaluate(BAR, name)
            assert bar['lead'] and 'data-lead' in bar['attrs'] and not bar['under'], (name, bar)
            assert bar['height'] == 66 and bar['centres'] and max(bar['centres']) - min(bar['centres']) <= 1, (name, bar)
            assert abs(bar['centres'][0] - 33) <= 1, (name, bar)
            if name == 'files':
                assert abs(bar['first'] - 20) <= 1, bar  # the folder path starts the band
            else:
                assert rail.locator('.section-row-title').all_inner_texts() == ['Skills', 'MCP servers', 'Browse', 'Sources']
                assert installed.is_visible() and installed.get_attribute('aria-current') == 'page'
                assert extensions.get_by_role('tablist').count() == 0
                assert extensions.locator('#skills-pane-installed').is_visible()
                assert refresh.is_visible()
                end = refresh.evaluate("""el => el.closest('.app-page-header').getBoundingClientRect().right
                    - el.getBoundingClientRect().right""")
                assert abs(end - 20) <= 1, end  # the page action ends the band beside the rail
            # The strip lends its shadows room below the bar but never takes a press meant for the page.
            assert bar['hitsPage'], (name, bar)
            setup_browser.capture(page, f'bar-a-{name}-{engine}-1087')
        # Settings keeps Search in the band; its selected list row names the page.
        _goto(page, 'settings')
        settings_bar = page.evaluate(BAR, 'settings')
        assert settings_bar['lead'] and 'data-lead' in settings_bar['attrs'] and 'data-empty' not in settings_bar['attrs']
        assert settings_bar['height'] == 66, settings_bar
        # The macOS window: the bar is the band, its controls centred on it; Widgets' band holds its name (owner
        # 27.11.2026), and the page's first card sits one inset (not two) under the band.
        for top in (66, 52, 33):
            _band(page, top)
            for name in ('skills', 'files'):
                _goto(page, name)
                native = page.evaluate(BAR, name)
                assert native['height'] == top and all(abs(c - top / 2) <= 1 for c in native['centres']), (top, name, native)
        _band(page)
        page.set_viewport_size({'width': 1280, 'height': 801})
        _goto(page, 'dashboard')
        page.locator('#page-dashboard [data-dashboard-tab="costs"]').click()
        dashboard_band = page.evaluate(BAR, 'dashboard')
        assert dashboard_band['height'] == 52 and dashboard_band['centres'] == [], dashboard_band
        _goto(page, 'widgets')
        page.locator('.widgets-card').first.wait_for()
        widgets = page.evaluate("""() => ({bar: document.querySelector('#page-widgets .app-page-header').getBoundingClientRect().height,
            empty: document.querySelector('#page-widgets .app-page-header').hasAttribute('data-empty'),
            name: document.querySelector('#page-widgets .app-page-title').getBoundingClientRect().width,
            card: document.querySelector('.widgets-card').getBoundingClientRect().top,
            margin: getComputedStyle(document.querySelector('#widgets-list')).marginTop})""")
        assert not widgets['empty'] and widgets['name'] > 1 and widgets['bar'] == 52 and widgets['margin'] == '0px', widgets
        assert abs(widgets['card'] - (52 + 16)) <= 1, widgets
        setup_browser.capture(page, f'bar-a-widgets-band-{engine}-956')
        # The Dashboard's vertical list keeps its nodes and focus through a resize. On a phone a row opens a
        # page level; its header's Back returns to that same row. On a desk the list stands beside the page.
        _goto(page, 'dashboard')
        page.evaluate("window.__strip = document.querySelector('#page-dashboard [role=tablist]')")
        assert page.locator('#page-dashboard [role=tablist]').get_attribute('aria-orientation') == 'vertical'
        assert page.locator('#page-dashboard [data-dashboard-tab]').count() == 7
        page.locator('#page-dashboard [data-dashboard-tab="costs"]').click()
        page.locator('#page-dashboard [data-dashboard-tab="costs"]').focus()
        page.set_viewport_size({'width': 390, 'height': 844})
        page.wait_for_function("document.documentElement.dataset.layout === 'stack'")
        phone = page.evaluate(BAR, 'dashboard')
        # One row whose controls stand 18px below a browser's top: 18 + 44 + the row's 5px foot.
        assert not phone['under'] and phone['height'] <= 67, phone
        # Residual guarantee: a chosen page survives narrowing. Return once to reach the retained list.
        assert page.locator('#page-costs').is_visible()
        page.locator('#page-dashboard .app-page-header [data-shell-back]').click()
        assert page.evaluate("""() => document.querySelector('#page-dashboard .dashboard-rail [role=tablist]') === window.__strip
            && document.activeElement?.dataset.dashboardTab === 'costs'""")
        page.locator('#page-dashboard [data-dashboard-tab="costs"]').click()
        page.locator('#page-costs').wait_for(state='visible')
        assert page.locator('#page-dashboard .app-page-header [data-dashboard-lead-name]').inner_text() == 'Costs'
        assert page.evaluate(BAR, 'dashboard')['height'] <= 67
        page.locator('#page-dashboard .app-page-header [data-shell-back]').click()
        assert page.evaluate("document.activeElement?.dataset.dashboardTab === 'costs'")
        setup_browser.capture(page, f'bar-a-dashboard-{engine}-390')
        page.set_viewport_size({'width': 1280, 'height': 801})
        page.wait_for_function("document.documentElement.dataset.layout === 'docked'")
        assert page.evaluate("document.querySelector('#page-dashboard .dashboard-rail [role=tablist]') === window.__strip")
        assert page.locator('#page-costs').is_visible()
        assert page.locator('#page-dashboard [role=tablist]').is_visible()

        # Extensions by its own address, so no return to Settings stands under its levels (its sidebar row is gone,
        # owner 24.11; entered through Settings' door it would be that jump's level).
        page.evaluate("location.hash = 'skills'")
        page.reload()  # the address is read when the page loads
        extensions.wait_for(state='visible')
        page.set_viewport_size({'width': 390, 'height': 844})
        back = extensions.get_by_role('button', name='Back to Extensions', exact=True)
        back.click()
        installed.wait_for()
        header = extensions.locator('.app-page-header')
        band = header.bounding_box()
        assert rail.bounding_box()['y'] >= band['y'] + band['height'] - 1
        assert extensions.locator('#skills-pane-installed').is_hidden()
        installed.click()
        assert rail.is_hidden() and extensions.locator('#skills-pane-installed').is_visible()
        assert header.get_by_role('heading', name='Skills', exact=True).is_visible()
        assert back.is_visible() and refresh.is_visible()
        assert page.evaluate(BAR, 'skills')['height'] <= 67
    finally:
        page.close()


# A board taller than the window: a route iframe (the skill's own page) the owner keeps running, then declarative
# cards. One load of its page means the frame never reloaded.
FRAME = ('<!doctype html><body style="margin:0;padding:16px;font:15px system-ui;color:#fff;background:#3a6ea5">'
         '<b>Cache Efficiency Snapshot</b><p>94.12% of 3.81 B input tokens were cache reads.</p></body>')
BOARD = [dict(skill='gate_skill', tab_id='cache', title='Cache Efficiency Snapshot',
              render={'kind': 'iframe', 'route': 'cache', 'height': 360, 'start': 'retain'})] + [dict(
    skill='gate_skill', tab_id=f'quota-{index}', title=f'Weekly quota {index}', render={
        'kind': 'declarative', 'schema_version': 1, 'components': [
            {'type': 'metric', 'label': 'Of 17 accounts', 'value': f'{index}.95'},
            {'type': 'markdown', 'text': '11 restricted · next reset Wed 21 Oct 09:00 · +0.24 if unused.'}]})
    for index in range(10)]

# A route frame mounts under a route lease (docs/WIDGET_HOST_PROTOCOL.md "Route leases"; widget_module.js): the host
# mints one, then the skill's page loads under the lease's own URL, never at the skill's route. Same token and shape as
# tests/test_widgets_ui_browser_identity.py.
LEASE = 'L' * 43


def _lease(route):
    """Mint, renew and revoke a route lease."""
    revoke = route.request.url.endswith('/revoke')
    route.fulfill(json={'ok': True} if revoke else {
        'token': LEASE, 'base_url': f'/api/widget-resources/{LEASE}/', 'expires_in': 120, 'renew_after': 40})


BOARD_EDGES = """() => {
    const page = document.querySelector('#page-widgets'), band = page.querySelector('.app-page-header');
    const list = page.querySelector('.widgets-scroll'), style = getComputedStyle(list);
    const b = band.getBoundingClientRect(), l = list.getBoundingClientRect();
    // Every point of the band across the board lands on the band (the window's handle, its name), never on a card or
    // its frame: the board starts under it.
    const missed = [];
    for (let y = b.top + 1; y < b.bottom; y += 10) for (let x = l.left + 1; x < l.right; x += 20) {
        const hit = document.elementFromPoint(x, y);
        if (!band.contains(hit)) missed.push([x, y, hit ? hit.className || hit.tagName : '']);
    }
    const under = [...page.querySelectorAll('.widgets-card')].some((c) => {
        const r = c.getBoundingClientRect(); return r.top < b.bottom && r.bottom > b.top; });
    return {scrolled: list.scrollTop, room: list.scrollHeight - list.clientHeight, mask: style.maskImage,
        padTop: parseFloat(style.paddingTop), under,
        webkitMask: style.webkitMaskImage, band: b.height, empty: band.hasAttribute('data-empty'),
        cursor: getComputedStyle(band).cursor, listTop: l.top, missed: missed.length, first: missed.slice(0, 4),
        frame: page.querySelector('[data-widget-key="gate_skill:cache"] iframe')?.__kept === true,
        page: document.scrollingElement.scrollWidth - innerWidth};
}"""


@pytest.mark.parametrize('theme', ['light', 'dark'])
def test_the_widgets_board_scrolls_with_crisp_edges_under_its_named_band(engine_ui, theme):
    """The owner's window (1100 × 750, macOS band): scrolled, the board's live cards keep crisp edges where the list
    cuts them, with no fade (DESIGN "Widgets board"), while other scroll bodies keep `.scroll-fade-y`. The band holds
    the place's name (owner 27.11.2026, place-name A), so the board starts under it and its cards stop at its edge,
    crisp; a press anywhere in the band lands on the band (the window's handle), never on a card. A frame the owner
    keeps running is the same frame, never reloaded, across scrolling, another page and a phone width."""
    engine = engine_ui['engine']
    settle = '() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))'
    loads = []

    def frame_page(route):
        loads.append(route.request.url)
        route.fulfill(content_type='text/html', body=FRAME)

    page = _open(engine_ui, 1100, 750)
    try:
        page.evaluate("theme => document.documentElement.dataset.theme = theme", theme)
        page.unroute('**/api/widgets')
        page.route('**/api/widgets', lambda r: r.fulfill(json={'ui_tabs': BOARD}))
        page.route('**/api/widgets/asset-leases**', _lease)
        page.route(f'**/api/widget-resources/{LEASE}/cache', frame_page)  # the lease's own URL of the skill's `cache` page
        _band(page)
        _goto(page, 'widgets')
        frame = page.locator('[data-widget-key="gate_skill:cache"] iframe')
        frame.wait_for()
        frame.evaluate("el => { el.__kept = true; }")
        child = frame.element_handle().content_frame()
        child.wait_for_load_state()
        child.evaluate("() => { window.__kept = 'same window'; }")
        page.wait_for_function("n => document.querySelectorAll('#widgets-list .widgets-card').length === n", arg=len(BOARD))
        page.locator('#page-widgets .widgets-scroll').evaluate("el => { el.scrollTop = 300; }")
        page.evaluate(settle)
        edges = page.evaluate(BOARD_EDGES)
        print(json.dumps({'widgets_board_edges': edges, 'engine': engine, 'theme': theme, 'viewport': [1100, 750]}))
        setup_browser.capture(page, f'widgets-board-scrolled-{engine}-{theme}-1100')
        assert edges['scrolled'] == 300 and edges['room'] > 300, edges
        assert edges['mask'] in (None, 'none') and edges['webkitMask'] in (None, 'none'), 'no fade over the cards'
        assert not edges['empty'] and edges['band'] == 52 and edges['listTop'] == 52 and edges['cursor'] == 'auto', edges
        # A scrolled card reaches under the band only as clipped geometry: no point of the band lands on it (missed).
        assert abs(edges['padTop'] - 16) <= 0.5 and edges['under'], edges
        assert not edges['missed'] and edges['frame'] and edges['page'] <= 0, edges
        # A card carried up into the named band still scrolls the board under it (widget_reorder.js reads the
        # scroller's box, the press holds the pointer), up to the board's top, and is dropped back unsaved by Escape.
        head = page.locator('#widgets-list .widgets-card-head').nth(2)
        head.scroll_into_view_if_needed()
        page.locator('#page-widgets .widgets-scroll').evaluate("el => { el.scrollTop += 200; }")
        box = head.bounding_box()
        page.mouse.move(box['x'] + box['width'] / 2, box['y'] + box['height'] / 2)
        page.mouse.down()
        page.mouse.move(box['x'] + box['width'] / 2, 300, steps=8)
        page.mouse.move(box['x'] + box['width'] / 2, 20, steps=12)
        page.wait_for_function("document.querySelector('#page-widgets .widgets-scroll').scrollTop === 0", timeout=8000)
        assert page.locator('#widgets-list [data-widget-lifted]').count() == 1, 'the card is still carried at the top'
        page.keyboard.press('Escape')
        page.mouse.up()
        # Another page's scroll body keeps the shared fade.
        _goto(page, 'settings')
        settings = page.locator('#page-settings [data-settings-home]').element_handle()  # the home is the scroll body
        page.wait_for_function("el => el.scrollHeight - el.clientHeight > 200", arg=settings)
        settings.evaluate("el => { el.scrollTop = 200; }")
        page.wait_for_function("el => el.hasAttribute('data-scroll-above')", arg=settings)
        assert 'gradient' in settings.evaluate("el => getComputedStyle(el).webkitMaskImage")
        # Back on the board, then a phone width without the band: the same frame and window, one load, no fade.
        _goto(page, 'widgets')
        page.evaluate("() => { delete document.documentElement.dataset.windowChrome; }")
        page.set_viewport_size({'width': 390, 'height': 844})
        page.wait_for_function("document.documentElement.dataset.layout === 'stack'")
        page.locator('#page-widgets .widgets-scroll').evaluate("el => { el.scrollTop = 300; }")
        page.evaluate(settle)
        phone = page.evaluate(BOARD_EDGES)
        print(json.dumps({'widgets_board_phone': phone, 'engine': engine, 'theme': theme, 'loads': len(loads)}))
        setup_browser.capture(page, f'widgets-board-scrolled-{engine}-{theme}-390')
        assert phone['scrolled'] == 300 and phone['mask'] in (None, 'none') and phone['webkitMask'] in (None, 'none'), phone
        assert phone['frame'] and phone['page'] <= 0, phone
        assert child.evaluate("() => window.__kept") == 'same window' and len(loads) == 1, loads
    finally:
        page.close()


# Locations as the gateway writes them (ouroboros/gateway/files.py): the root's absolute path, then one crumb per
# folder. Nine deep, and two deep with a name longer than a narrow bar holds.
CURRENT = 'review-ledger-primary-builder-response-change-coupling'
DEEP = ['/Users/owner', 'Ouroboros', 'data', 'task_results', 'artifacts', 'ceb8e6e2', 'source_handles',
        'context_checkpoints', CURRENT]

LOCATION = """() => {
    const box = el => { const r = el.getBoundingClientRect(); return {left: r.left, right: r.right, w: r.width, h: r.height, cx: r.left + r.width / 2, cy: r.top + r.height / 2}; };
    const header = document.querySelector('#page-files .app-page-header');
    const trail = header.querySelector('.app-page-lead > .files-breadcrumb');
    const crumbs = [...trail.querySelectorAll('.files-crumb')];
    const view = box(trail), end = box(header.querySelector('.app-page-toolbar')).left;
    // Whole within a pixel (a scroll offset is whole pixels, a strip's width need not be), and pressable there.
    const seen = el => { const r = box(el); const hit = document.elementFromPoint(r.cx, r.cy);
        return r.left >= view.left - 1 && r.right <= Math.min(view.right, end) + 1 && (hit === el || el.contains(hit)); };
    const current = crumbs[crumbs.length - 1];
    return {names: crumbs.map(el => el.textContent), seen: crumbs.map(seen), bar: box(header).h, view: view.w,
        current: box(current).w, cut: current.scrollWidth > current.clientWidth, ellipsis: getComputedStyle(current).textOverflow,
        hidden: trail.scrollWidth - trail.clientWidth, overflow: getComputedStyle(trail).overflowX,
        fades: ['data-scroll-start', 'data-scroll-end'].filter(name => trail.hasAttribute(name)),
        page: document.scrollingElement.scrollWidth - innerWidth};
}"""


def _location(page, names):
    crumbs = [{'name': name, 'path': '/'.join(names[1:index + 1]) or '.'} for index, name in enumerate(names)]
    page.unroute('**/api/files/list*')
    page.route('**/api/files/list*', lambda r: r.fulfill(json={
        'path': crumbs[-1]['path'], 'parent_path': crumbs[-2]['path'], 'breadcrumb': crumbs,
        'entries': [{'name': 'notes.md', 'path': 'notes.md', 'type': 'file', 'size': 50}]}))
    page.locator('#files-refresh').click()
    page.wait_for_function("names => [...document.querySelectorAll('#page-files .files-crumb')].map(el => el.textContent)"
                           ".join('/') === names.join('/')", arg=names)
    page.evaluate('() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))')


# The last separator wholly in the location's view, and whether a pointer there lands on the location.
SEPARATOR = """() => { const strip = document.querySelector('#page-files .app-page-lead > .files-breadcrumb');
    const box = strip.getBoundingClientRect();
    const r = [...strip.querySelectorAll('.files-crumb-sep')].map(n => n.getBoundingClientRect())
        .filter(b => b.width > 0 && b.left >= box.left && b.right <= box.right).at(-1);
    if (!r) return null;
    const x = r.left + r.width / 2, y = r.top + r.height / 2;
    return { x, y, hit: strip.contains(document.elementFromPoint(x, y)) }; }"""


@pytest.mark.parametrize('width', [720, 1060])
def test_files_location_keeps_every_folder_reachable_in_the_bar(engine_ui, width):
    # The bar is one row, so a location longer than its start scrolls there, as a tab strip does: it rests at its
    # end with the folder you are in whole in view (ellipsized only past the bar's start), fades where folders hide,
    # and a sideways wheel and the keyboard reach every one of them. No folder is dropped or cut off unseen.
    engine = engine_ui['engine']
    page = _open(engine_ui, width, 801)
    try:
        _goto(page, 'files')
        for kind, names in (('deep', DEEP), ('long', DEEP[:1] + [CURRENT])):
            _location(page, names)
            rest = page.evaluate(LOCATION)
            print(json.dumps({'files_location': rest, 'kind': kind, 'engine': engine, 'width': width}))
            setup_browser.capture(page, f'files-location-{kind}-{engine}-{width}')
            assert rest['names'] == names and rest['bar'] == 66 and rest['page'] <= 0, rest
            assert rest['seen'][-1] and rest['current'] <= rest['view'] + 0.5, 'the folder you are in, whole in view'
            assert not rest['cut'] or rest['ellipsis'] == 'ellipsis', rest
            if rest['hidden'] > 1:
                assert rest['overflow'] in ('auto', 'scroll') and rest['fades'] == ['data-scroll-start'], rest
            # A sideways wheel (a trackpad's swipe) scrolls the location to its start and back, from a separator as from
            # a name: the band passes other presses to the list, but a location that scrolls takes the pointer whole.
            trail = page.locator('#page-files .app-page-lead > .files-breadcrumb')
            sep = page.evaluate(SEPARATOR)
            if rest['hidden'] > 1:
                assert sep and sep['hit'], ('a wheel on a separator reaches the location', sep)
            if sep:
                page.mouse.move(sep['x'], sep['y'])
            else:
                trail.hover()
            page.mouse.wheel(-4000, 0)
            page.wait_for_function("el => el.scrollLeft <= 1", arg=trail.element_handle())
            page.wait_for_function(f"() => ({LOCATION})().seen[0]")
            assert page.evaluate(LOCATION)['seen'][0], 'the root is reachable by a pointer'
            page.mouse.wheel(4000, 0)
            page.wait_for_function("el => el.scrollLeft >= el.scrollWidth - el.clientWidth - 1", arg=trail.element_handle())
            # Wait for hit-tested geometry too: the wheel's visual scroll can settle after its offset.
            page.wait_for_function(f"() => ({LOCATION})().seen.at(-1)")
            assert page.evaluate(LOCATION)['seen'][-1]
            # The keyboard: each folder in turn comes into view where it can be pressed.
            crumbs = page.locator('#page-files .app-page-lead .files-crumb')
            for index in range(crumbs.count()):
                crumbs.nth(index).focus()
                page.wait_for_function(f"index => ({LOCATION})().seen[index]", arg=index)
                assert page.evaluate(LOCATION)['seen'][index], (kind, index)
    finally:
        page.close()


@pytest.mark.parametrize('theme', ['light', 'dark'])
def test_files_navigation_and_actions_survive_sidebar_resizing(engine_ui, theme):
    """A docked 720px window keeps Files' 320px floor during and after a drag; use its real resize handle."""
    page = _open(engine_ui, 720, 801)
    engine = engine_ui['engine']
    try:
        page.evaluate("theme => { document.documentElement.dataset.theme = theme; }", theme)
        _goto(page, 'files')
        _location(page, DEEP)
        page.evaluate("""() => { window.__filesNodes = ['files-breadcrumb', 'files-new-file', 'files-new-dir']
            .map(id => document.getElementById(id)); document.getElementById('files-new-file').focus(); }""")
        handle = page.locator('#primary-sidebar > .resize-handle').bounding_box()
        start_x = handle['x'] + handle['width'] / 2
        # Owner 14.11; DESIGN "Resizing": drag from the shown box, within the sidebar and room's bounds
        # (8f5ea4856). Probe just above the room's floor during the drag, then overshoot the sidebar's cap.
        start_width = page.locator('#primary-sidebar').bounding_box()['width']
        page.mouse.move(start_x, handle['y'] + handle['height'] / 2)
        page.mouse.down()
        # Check during the drag as well as after release, without a window resize event.
        page.mouse.move(start_x + 385 - start_width, handle['y'] + handle['height'] / 2, steps=12)
        page.wait_for_function("Math.round(document.getElementById('content').getBoundingClientRect().width) === 335")
        page.evaluate('() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))')
        setup_browser.capture(page, f'files-sidebar-drag-{engine}-{theme}')
        assert page.locator('#files-breadcrumb').evaluate("el => el.closest('.app-page-lead') !== null")
        assert page.evaluate("document.activeElement === window.__filesNodes[1]")
        page.mouse.move(start_x + 560 - start_width, handle['y'] + handle['height'] / 2)
        page.mouse.up()
        page.wait_for_function("Math.round(document.getElementById('content').getBoundingClientRect().width) === 320")
        # Reveal Paste through the real file menu, making the action group wider than the available column.
        page.locator('#files-list .files-entry').filter(has_text='notes.md').click(button='right')
        page.locator('#files-context-menu [data-action="copy"]').click()
        controls = page.locator('#files-breadcrumb .files-crumb, #page-files .app-page-toolbar button:visible')
        measured = []
        for index in range(controls.count()):
            control = controls.nth(index)
            control.scroll_into_view_if_needed()
            assert control.evaluate("""el => { const r = el.getBoundingClientRect(), content = document.getElementById('content').getBoundingClientRect();
                const hit = document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2);
                return r.width > 0 && r.left >= content.left && r.right <= content.right + 1 && (hit === el || el.contains(hit)); }"""), control.evaluate("el => ({box: el.getBoundingClientRect().toJSON(), html: el.outerHTML})")
            control.click(trial=True)
            measured.append({'name': control.inner_text(), 'box': control.bounding_box()})
        print(json.dumps({'files_narrow_controls': measured, 'engine': engine, 'theme': theme, 'content_width': 320}))
        assert page.evaluate('document.scrollingElement.scrollWidth <= innerWidth')
        assert page.locator('#page-files .app-page-title').evaluate("el => getComputedStyle(el).clipPath === 'inset(50%)'")
        page.locator('#files-new-file').scroll_into_view_if_needed()
        setup_browser.capture(page, f'files-sidebar-narrow-{engine}-{theme}')
        page.locator('#files-new-file').click()
        page.locator('.files-editor').fill('Draft kept while the sidebar and window change width.')

        def widen_then_phone():
            page.set_viewport_size({'width': 1060, 'height': 801})
            page.wait_for_function("document.querySelector('#page-files .app-page-header').hasAttribute('data-lead')")
            page.set_viewport_size({'width': 390, 'height': 844})
            page.wait_for_function("document.documentElement.dataset.layout === 'stack'")

        def kept(place):
            return page.evaluate(f"""window.__filesNodes.every(el => el === document.getElementById(el.id))
                && document.activeElement === {place}
                && !!window.__filesNodes[0].closest('.files-browser-header')""")
        # In a page this narrow a chosen file replaces the list (DESIGN "Page header"), `+ File` and the location with
        # it: the owner's place is the draft. Same nodes and place when the column widens and when the window enters
        # the phone layout.
        widen_then_phone()
        assert kept("document.querySelector('.files-editor')")
        assert page.locator('.files-editor').input_value() == 'Draft kept while the sidebar and window change width.'
        # Back to the list, where `+ File` is shown: the same nodes and a focused action keep their place through the
        # same two moves.
        page.locator('[data-shell-back]').click()
        page.locator('#files-new-file').focus()
        widen_then_phone()
        assert kept('window.__filesNodes[1]')
    finally:
        setup_browser.capture(page, f'files-sidebar-final-{engine}-{theme}')
        page.close()


@pytest.mark.parametrize('theme', ['light', 'dark'])
def test_extensions_pages_and_existing_toolbar_survive_a_narrow_content_column(engine_ui, theme):
    """Extensions (the place whose id stays `skills`): the skill view's actions end the band and stay inside the content
    column when a sidebar drag narrows it; its pages are the list's rows, never tabs, and each row still opens its page."""
    page = _open(engine_ui, 720, 801)
    try:
        page.unroute('**/api/extensions')
        page.route('**/api/extensions', lambda route: route.fulfill(json={'skills': [
            {'name': f'update-{i}', 'description': 'Test update', 'enabled': True, 'loaded': True,
             'review_status': 'pass', 'review_gate': 'pass', 'install': {'basis': 'trusted',
             'source': {'id': 'official'}, 'release': {'version': '1'},
             'update_available': {'digest': str(i) * 64, 'version': '2'}}} for i in (1, 2)], 'live': {}}))
        page.evaluate("theme => document.documentElement.dataset.theme = theme", theme)
        _goto(page, 'skills')
        page.evaluate("() => window.dispatchEvent(new CustomEvent('ouro:open-skills', { detail: { skill: 'update-1' } }))")
        page.locator('#skills-update-all').wait_for()
        assert page.locator('#page-skills [role="tab"]').count() == 0
        page.evaluate("window.__skillsViews = document.querySelector('[data-extensions-views]')")
        handle = page.locator('#primary-sidebar > .resize-handle').bounding_box()
        page.mouse.move(handle['x'] + handle['width'] / 2, handle['y'] + handle['height'] / 2)
        page.mouse.down()
        page.mouse.move(558, handle['y'] + handle['height'] / 2, steps=12)
        page.mouse.up()
        page.wait_for_function("document.getElementById('content').clientWidth === 320")
        assert page.locator('#page-skills .app-page-title').evaluate("el => getComputedStyle(el).clipPath === 'inset(50%)'")
        assert page.locator('[data-extensions-views]').evaluate('el => el === window.__skillsViews')
        for selector in ('#skills-update-all', '#skills-refresh'):
            button = page.locator(selector)
            button.scroll_into_view_if_needed()
            assert button.evaluate("el => { const r=el.getBoundingClientRect(), c=document.getElementById('content').getBoundingClientRect(); return r.left >= c.left && r.right <= c.right; }")
            button.click(trial=True)
        setup_browser.capture(page, f'extensions-sidebar-narrow-{engine_ui["engine"]}-{theme}')
        for name, pane in (('sources', '#skills-pane-sources'), ('browse', '#skills-pane-browse'), ('installed', '#skills-pane-installed')):
            row = page.locator(f'#page-skills [data-extensions-open="{name}"]')
            if not row.is_visible():  # one column: Back returns to the list, whose row opens the page
                page.locator('#page-skills [data-shell-back]').click()
            row.click()
            page.locator(pane).wait_for(state='visible')
        page.set_viewport_size({'width': 1280, 'height': 801})
        page.wait_for_function("document.querySelector('#page-skills .extensions-shell').dataset.sectionView === 'page'")
        assert page.locator('#page-skills [data-extensions-open="installed"]').get_attribute('aria-current') == 'page'
        assert page.evaluate('document.scrollingElement.scrollWidth <= innerWidth')
        # The page column keeps a single round return and the existing toolbar, above/below 40rem.
        for column in (488, 733):
            page.set_viewport_size({'width': column + 297 + 40, 'height': 801})  # the column, its border and the rail's 40px
            page.evaluate("document.documentElement.style.setProperty('--sidebar-width', '296px')")
            _goto(page, 'settings')
            page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
            assert page.evaluate("() => window.__ouroSettings.open('installed', { opener: document.querySelector('#page-settings [data-settings-open=\"page:skills\"]') })") is not False
            page.locator('#page-skills [data-extensions-rail]').wait_for(state='visible' if column >= 640 else 'hidden')
            page.locator('#skills-pane-installed').wait_for(state='visible')
            lead = page.locator('#page-skills [data-shell-back]')
            assert lead.get_attribute('aria-label') == lead.get_attribute('title') == 'Back to Settings'
            # A return to another place names it (owner 27.11.2026): `‹ Settings`, then the page's own name, one line.
            named = lead.evaluate("""n => ({words: n.querySelector('.shell-back-label')?.innerText.trim() || '',
                wide: n.offsetWidth > n.offsetHeight, name: n.closest('.section-lead-page')
                    .querySelector('[data-extensions-lead-name]').getBoundingClientRect().width})""")
            assert named['words'] == 'Settings' and named['wide'] and named['name'] > 1, (column, named)
            assert page.locator('#page-skills [data-shell-back]:visible').count() == 1
            for selector in ('#skills-update-all', '#skills-refresh'):
                button = page.locator(selector)
                assert button.evaluate("el => { const r=el.getBoundingClientRect(), c=document.getElementById('content').getBoundingClientRect(); return r.left >= c.left && r.right <= c.right; }")
                button.click(trial=True)
            assert page.locator('#page-skills [role="tab"]').count() == 0
            lead.click()
            page.locator('#page-settings.active').wait_for(state='visible')
    finally:
        page.close()


ANSWERED = {'quiz_id': 'q-chosen', 'state': 'answered', 'asked_at': '2026-10-21T19:56:00Z', 'host_facts': FACTS,
            'question': 'Who finishes the saved Codex work on SQLite?',
            'options': ['A — keep it with the same Codex', 'B — hand the saved candidate to one Ouroboros author',
                        'C — keep it saved, no continuation'],
            'option_details': ['Keeps the original author and context.', 'Reconcile the base first, then tests and review.',
                               'Code and results stay; nothing new runs.'],
            'recommended_index': 0, 'answered_index': 1,
            'assumption': 'Finishing the audit and keeping an exact handoff.'}
WORDS = {**ANSWERED, 'quiz_id': 'q-words', 'asked_at': '2026-10-21T19:57:00Z', 'answered_index': None,
         'comment': 'finish it yourself, but ask me questions after the review panel'}
CHOICE_VIEW = """() => [...document.querySelectorAll('#chat-messages .chat-bubble')].filter(b => b.querySelector('.chat-quiz-card'))
    .map(bubble => { const card = bubble.querySelector('.chat-quiz-card'); const options = [...card.querySelectorAll('.chat-quiz-option')];
        return {id: card.dataset.quizId, state: card.dataset.state,
            chosen: options.map(o => o.classList.contains('chosen')),
            names: options.map(o => o.querySelector('.chat-quiz-option-chosen-name')?.textContent || ''),
            fills: options.map(o => getComputedStyle(o).backgroundColor),
            recommended: options.map(o => !!o.querySelector('.chat-quiz-option-recommended')),
            details: options.map(o => o.querySelector('.chat-quiz-option-detail')?.textContent || ''),
            answer: card.querySelector('.chat-quiz-answer')?.textContent || '',
            assumption: card.querySelector('.chat-quiz-assumption')?.textContent || '',
            parts: [...bubble.children].filter(el => !el.hidden).map(el => el.classList[0]),
            text: bubble.textContent}; })"""


def _seed_answered(page):
    def row(block):
        return {'role': 'assistant', 'msg_type': 'quiz', 'task_id': 'task-sqlite', 'chat_id': 1, 'ts': block['asked_at'],
                'text': block['question'], 'quiz': {k: v for k, v in block.items() if k != 'question' and v is not None}}
    page.route('**/api/projects', lambda r: r.fulfill(json={'projects': []}))
    page.route('**/api/state', lambda r: r.fulfill(json={
        'sha': 'browser-fixture', 'supervisor_ready': True, 'active_chat_activities': [], 'projects': [],
        'project_chat_ids': [], 'current_questions': [], 'current_questions_complete': True,
        'main_attention': [], 'main_attention_complete': True}))
    page.route('**/api/chat/history*', lambda r: r.fulfill(json={'messages': [row(ANSWERED), row(WORDS)], 'progress': [], 'has_more': False,
                                                               'page_cursor': 'recent', 'profile_scope': setup_browser.PREVIEW_SCOPE}))
    page.route('**/api/tasks/task-sqlite', lambda r: r.fulfill(json={
        'task_id': 'task-sqlite', 'owner_quiz': {ANSWERED['quiz_id']: ANSWERED, WORDS['quiz_id']: WORDS}}))


# Refined A (owner 21.10) changed only the bubble's last line: an answered question keeps every option, its details and
# the recommendation, marks the recorded choice (`Your choice`, the chosen fill) and keeps the owner's own words and the
# signature line, live and after a reload alike. Words without a chosen option mark no option.
@pytest.mark.parametrize('theme', ['light', 'dark'])
@pytest.mark.parametrize('width,height', [(1100, 750), (400, 800)])
def test_answered_question_keeps_its_choice_and_words_after_reload_without_the_host_sentence(engine_ui, width, height, theme):
    page = _open(engine_ui, width, height, theme, seed=_seed_answered)
    try:
        page.locator('#chat-messages .chat-quiz-card[data-quiz-id="q-words"]').wait_for()
        for attempt in ('live', 'reload'):
            if attempt == 'reload':
                engine_ui['errors'].watch(page)  # the reload may cut off its own reads (tests/ui_console_errors.py)
                page.reload()
                page.locator('#chat-messages .chat-quiz-card[data-quiz-id="q-words"]').wait_for()
            views = {view['id']: view for view in page.evaluate(CHOICE_VIEW)}
            chosen, words = views['q-chosen'], views['q-words']
            print(json.dumps({'answered_question': views, 'attempt': attempt, 'engine': engine_ui['engine'],
                              'viewport': [width, height], 'theme': theme}))
            assert chosen['state'] == words['state'] == 'answered', views
            assert chosen['chosen'] == [False, True, False] and chosen['names'] == ['', 'Your choice', ''], chosen
            assert chosen['fills'][1] != chosen['fills'][0] == chosen['fills'][2], 'the recorded choice wears its own fill'
            assert chosen['recommended'] == [True, False, False] and chosen['details'] == ANSWERED['option_details'], chosen
            assert words['chosen'] == [False, False, False] and words['names'] == ['', '', ''], words
            assert words['answer'] == "Owner's answer: " + WORDS['comment'], words
            for view in (chosen, words):
                assert view['assumption'], view
                assert view['parts'][-1] == 'msg-time' and FACTS not in view['text'], view
        page.locator('#chat-messages .chat-quiz-card[data-quiz-id="q-chosen"]').evaluate(
            "el => el.scrollIntoView({block: 'center'})")
        setup_browser.capture(page, f'question-answered-{engine_ui["engine"]}-{width}-{theme}')
    finally:
        page.close()


# A box as painted: none for an element with no client rect or no area (one under a hidden column reads as all-zero
# numbers, which would compare as if it stood there).
PAINTED = "(el) => { if (!el || !el.getClientRects().length) return null; const r = el.getBoundingClientRect(); return r.width > 0 && r.height > 0 ? r : null; }"
# What a header paints after a return: its Back's form, whether the destination's words show, the page's own name and
# controls. `root` is the header; `name` its own title.
RETURN_PAINT = """([root, name, control]) => {
    const header = document.querySelector(root), back = header.querySelector('[data-shell-back]'), painted = %s;
    const box = (el) => { const r = painted(el); return r && {x: r.x, w: r.width, h: r.height, right: r.right}; };""" % PAINTED + """
    const words = back.querySelector('.shell-back-label');
    const title = header.querySelector(name), act = control ? header.querySelector(control) : null;
    const actBox = box(act);
    return {back: box(back), words: words && getComputedStyle(words).display !== 'none' ? words.textContent : '',
        wordsW: words && getComputedStyle(words).display !== 'none' ? words.getBoundingClientRect().width : 0,
        title: box(title), titleWhole: title ? title.scrollWidth <= title.clientWidth + 0.5 : null, control: actBox,
        right: header.getBoundingClientRect().right};
}"""
# A Dashboard page's band row as drawn: whether the page column's lead overflows, and the painted boxes of Back and of
# the page's own command in it (`control`: Costs' Refresh, Logs' Clear).
PAGE_ROW = """(control) => {
    const lead = document.querySelector('#page-dashboard > .app-page-header .section-lead-page'), painted = %s;
    const box = (el) => { const r = painted(el); return r && {left: r.left, right: r.right, cy: r.top + r.height / 2}; };""" % PAINTED + """
    return {layout: document.documentElement.dataset.layout, overflow: lead.scrollWidth - lead.clientWidth,
        back: box(lead.querySelector('[data-shell-back]')), name: box(lead.querySelector('[data-dashboard-lead-name]')),
        control: box(lead.querySelector(control))};
}"""
BETA = {**PROJECT, 'id': 'proj-beta', 'name': 'Beta', 'chat_id': 43}
LONG_TOO = {**PROJECT, 'id': 'proj-long-too', 'name': 'Review the sidebar navigation and keyboard shortcuts for accessibility', 'chat_id': 45}
NAMED_SETTINGS = {**PROJECT, 'id': 'proj-settings', 'name': 'Settings', 'chat_id': 44}
ROOMS = [PROJECT, BETA, LONG_TOO, NAMED_SETTINGS]


def _two_projects(page):
    _seed(page)
    page.route('**/api/projects', lambda r: r.fulfill(json={'projects': ROOMS}))
    page.route('**/api/projects?id=*', lambda r: answer_projects(r, ROOMS))


def _project(page, project):
    page.evaluate("""p => window.dispatchEvent(new CustomEvent('ouro:project-conversion',
        {detail: {result: Promise.resolve({project: p})}}))""", project)
    page.wait_for_function("name => document.querySelector('.project-panel.open #project-panel-title')?.textContent === name",
                           arg=project['name'])


def test_a_named_return_yields_to_the_pages_own_name_and_controls(engine_ui):
    """A return from a long-named Project (owner 27.11.2026: the return names where it leads; the page's own name and
    controls win): on each side of the header's own width, for a section page (Dashboard › Logs, its filters and
    Clear; Dashboard › Costs and its Refresh), a name-only header (Circles) and a room header (a Project opened from
    it), which Back form paints, whether the destination's words show, and that the page's own name stays whole and its
    controls stay in the window. Costs' row is also read where its Refresh joined it (#4373 item 3, 670 to 760 px), and on
    a phone's one column (390 px) Back, the page's name and its command (Costs' Refresh, Logs' Clear) share the first row."""
    page = _open(engine_ui, 1280, 801, seed=_two_projects)
    try:
        _band(page, 66)
        seen = {}
        settle = '() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))'

        def from_long_project(event, wait):
            # A fresh start each time: Main by its sidebar row (a sidebar choice clears every return), the long Project.
            page.locator('[data-nav-page="chat"]').click()
            _project(page, PROJECT)
            page.evaluate(event)
            page.wait_for_function(wait)
            page.evaluate(settle)

        for width, sidebar in ((1280, ''), (1110, ''), (860, '600px')):  # the last: the room's 320px minimum column
            page.set_viewport_size({'width': width, 'height': 801})
            page.evaluate("w => w ? document.documentElement.style.setProperty('--sidebar-width', w) : null", sidebar)
            from_long_project("() => window.dispatchEvent(new CustomEvent('ouro:open-dashboard', {detail: {tab: 'logs'}}))",
                              "() => document.querySelector('#page-dashboard.active [data-shell-back]')")
            logs = page.evaluate(RETURN_PAINT, ['#page-dashboard > .app-page-header', '[data-dashboard-lead-name]', '.logs-kinds button'])
            logs['filters'] = page.evaluate("() => document.querySelector('#page-dashboard .logs-kinds').getBoundingClientRect().width")
            logs['clear'] = page.evaluate(f"() => ({PAINTED})(document.querySelector('#page-dashboard .logs-clear-list'))?.right ?? null")
            logs['content'] = page.evaluate("() => document.getElementById('content').getBoundingClientRect().width")
            from_long_project("() => window.dispatchEvent(new CustomEvent('ouro:open-dashboard', {detail: {tab: 'costs'}}))",
                              "() => document.querySelector('#page-dashboard.active [data-shell-back]') && document.querySelector('#btn-refresh-costs:not([hidden])')")
            costs = page.evaluate(RETURN_PAINT, ['#page-dashboard > .app-page-header', '[data-dashboard-lead-name]', '#btn-refresh-costs'])
            from_long_project("() => window.dispatchEvent(new CustomEvent('ouro:open-circles'))",
                              "() => document.querySelector('#page-circles.active [data-shell-back]')")
            circles = page.evaluate(RETURN_PAINT, ['#page-circles > .app-page-header', '.app-page-title', '.app-page-toolbar button'])
            from_long_project(f"() => window.dispatchEvent(new CustomEvent('ouro:open-project', {{detail: {{project: {json.dumps(BETA)}}}}}))",
                              "() => document.querySelector('.project-panel.open #project-panel-title')?.textContent === 'Beta'")
            room = page.evaluate(RETURN_PAINT, ['.project-panel.open .project-panel-bar', '#project-panel-title', '[data-chat-command="panic"]'])
            from_long_project("() => window.dispatchEvent(new CustomEvent('ouro:open-skills', {detail: {skill: 'fixture'}}))",
                              "() => document.querySelector('#page-skills.active [data-shell-back]')")
            skills = page.evaluate(RETURN_PAINT, ['#page-skills > .app-page-header', '[data-extensions-lead-name]', '#skills-refresh'])
            # The page's own controls stay one line each beside the return (they never wrap because of it).
            skills['wrapped'] = page.evaluate("""() => [...document.querySelectorAll('#page-skills > .app-page-header .extensions-toolbar button')]
                .filter((b) => b.getClientRects().length && b.getBoundingClientRect().height > 31).map((b) => b.id)""")
            seen[width] = {'logs': logs, 'costs': costs, 'circles': circles, 'room': room, 'skills': skills}
        # Costs' row where its page control joined it: Back, the page's name and Refresh on one line that never overflows;
        # on a phone's one column the same, and Logs' Clear ends its first row the same way.
        page.set_viewport_size({'width': 1280, 'height': 801})
        page.evaluate("() => document.documentElement.style.removeProperty('--sidebar-width')")
        from_long_project("() => window.dispatchEvent(new CustomEvent('ouro:open-dashboard', {detail: {tab: 'costs'}}))",
                          "() => document.querySelector('#btn-refresh-costs:not([hidden])')")
        rows = {}
        for width in (390, 670, 715, 760):
            page.set_viewport_size({'width': width, 'height': 801})
            page.evaluate(settle)
            rows[width] = page.evaluate(PAGE_ROW, '#btn-refresh-costs')
        page.set_viewport_size({'width': 390, 'height': 801})
        page.evaluate("() => window.dispatchEvent(new CustomEvent('ouro:open-dashboard', {detail: {tab: 'logs'}}))")
        page.wait_for_function("() => document.querySelector('#page-dashboard .logs-clear-list')?.getClientRects().length")
        page.evaluate(settle)
        rows['logs-390'] = page.evaluate(PAGE_ROW, '.logs-clear-list')
        # Long names on both sides in a room bar at the widths around its threshold (a 1600 px window): once the panel
        # has settled, Back's centre is Back's, it never overlaps the opened room's name, it is the round arrow or a
        # capsule whose word reads, and a click on its centre returns to the first room.
        page.set_viewport_size({'width': 1600, 'height': 801})
        page.evaluate("() => document.documentElement.style.removeProperty('--sidebar-width')")
        for panel in (670, 675, 700, 760):
            page.evaluate("w => document.documentElement.style.setProperty('--project-panel-width', w + 'px')", panel)
            from_long_project(f"() => window.dispatchEvent(new CustomEvent('ouro:open-project', {{detail: {{project: {json.dumps(LONG_TOO)}}}}}))",
                              f"() => document.querySelector('.project-panel.open #project-panel-title')?.textContent === {json.dumps(LONG_TOO['name'])}")
            page.wait_for_function("() => document.getAnimations().every((a) => a.playState !== 'running' || a.effect?.getComputedTiming?.().iterations === Infinity)")
            page.evaluate(settle)
            paint = page.evaluate(RETURN_PAINT, ['.project-panel.open .project-panel-bar', '#project-panel-title', '[data-chat-command="panic"]'])
            paint['centre'] = page.evaluate("""() => { const b = document.querySelector('.project-panel.open [data-shell-back]').getBoundingClientRect();
                const x = b.left + b.width / 2, y = b.top + b.height / 2;
                return {x, y, mine: Boolean(document.elementFromPoint(x, y)?.closest('[data-shell-back]'))}; }""")
            seen[f'room-{panel}'] = paint
            page.mouse.click(paint['centre']['x'], paint['centre']['y'])
            page.wait_for_function("name => document.querySelector('.project-panel.open #project-panel-title')?.textContent === name", arg=PROJECT['name'])
        print(json.dumps({'named_return_paint': seen, 'costs_rows': rows, 'engine': engine_ui['engine']}))
        setup_browser.capture(page, f'named-return-yields-{engine_ui["engine"]}')
        rooms = {key: seen.pop(key) for key in [k for k in seen if str(k).startswith('room-')]}
        for width, places in seen.items():
            for where, paint in places.items():
                # Always: the page's own name whole, its controls inside the window, the return never wider than 16rem.
                assert paint['title'] and paint['title']['w'] > 1 and paint['titleWhole'], (width, where, paint)
                assert paint['back'] and paint['control'], (width, where, 'Back and the page\'s control are painted', paint)
                assert paint['back']['w'] <= 256.5 and paint['control']['right'] <= paint['right'] + 0.5, (width, where, paint)
            logs = seen[width]['logs']
            assert logs['filters'] >= 60 and logs['clear'] is not None and logs['clear'] <= width, (width, logs)
        # The wide side names where the return leads; the narrow side keeps the circle, its words gone.
        wide, narrow = seen[1280], seen[860]
        assert all(wide[where]['words'].startswith('Notifications') for where in ('logs', 'costs', 'circles')), wide
        assert narrow['logs']['content'] <= 330, narrow['logs']  # the room's minimum column
        assert wide['logs']['back']['w'] > wide['logs']['back']['h'], wide
        for where in ('logs', 'costs', 'circles', 'room'):
            assert narrow[where]['words'] == '' and abs(narrow[where]['back']['w'] - narrow[where]['back']['h']) < 1, (where, narrow)
        for width, row in rows.items():
            assert row['back'] and row['control'], (width, 'Back and the command are painted before they are compared', row)
            # Logs' rail runs to the page's edges past the column (its own sideways scroller): only Costs' row has no overflow.
            logs = width == 'logs-390'
            assert (logs or row['overflow'] <= 0.5) and row['control']['right'] <= (390 if logs else width) + 0.5, (width, row)
            assert row['control']['left'] >= row['back']['right'] - 0.5 and abs(row['control']['cy'] - row['back']['cy']) < 1, (width, row)
            # On a phone the page's name is on that row too, painted between Back and the command (review delta of
            # 02.12.2026); the docked rows of 670 to 760 px leave the name to the page's own title.
            if width in (390, 'logs-390'):
                assert row['name'] and row['back']['right'] - 0.5 <= row['name']['left'] and row['name']['right'] <= row['control']['left'] + 0.5 \
                    and abs(row['name']['cy'] - row['back']['cy']) < 2, (width, 'the page name stands between Back and the command', row)
        for key, room in rooms.items():
            back, title = room['back'], room['title']
            assert back and title, (key, room)
            assert room['centre']['mine'] and back['right'] <= title['x'] + 0.5, (key, room)
            assert back['w'] >= back['h'] - 0.5, (key, room)  # never narrower than the round arrow
            assert (room['wordsW'] >= 36) if room['words'] else abs(back['w'] - back['h']) < 1, (key, room)  # a word that reads, or round
            assert title['w'] > back['w'] and room['control']['right'] <= room['right'] + 0.5, (key, room)
        assert rooms['room-760']['words'].startswith('Notifications'), rooms['room-760']
        for width, places in seen.items():
            assert not places['skills']['wrapped'], (width, places['skills'])
    finally:
        page.close()


DASHBOARD_PLACE = """() => {
    const page = document.querySelector('#page-dashboard'), header = page.querySelector(':scope > .app-page-header');
    const title = header.querySelector('.app-page-title').getBoundingClientRect(), rail = page.querySelector('.section-rail');
    const row = rail.querySelector('.section-row').getBoundingClientRect(), body = page.querySelector('.dashboard-panel:not([hidden])');
    return {titleX: title.x, titleY: title.y, headerBottom: header.getBoundingClientRect().bottom, position: getComputedStyle(header).position,
        railTop: rail.getBoundingClientRect().top, row: row.top, panel: body ? body.getBoundingClientRect().top : null};
}"""


@pytest.mark.parametrize('band', [66, 0], ids=['mac-band', 'browser'])
def test_dashboard_heading_stays_put_on_every_page(engine_ui, band):
    """The Dashboard's name over its list (owner 27.11.2026) stands still while the chosen page changes, on all seven
    pages, and the band is a row of the page (never laid over the rail, so a short window's scrolled rows never pass
    behind the name)."""
    page = _open(engine_ui, 1230, 520)
    try:
        if band:
            _band(page, band)
        _goto(page, 'dashboard')
        tabs = page.locator('#page-dashboard [data-dashboard-tab]').evaluate_all('els => els.map(e => e.dataset.dashboardTab)')
        assert len(tabs) == 7, tabs
        seen = {}
        for tab in tabs:
            page.locator(f'#page-dashboard [data-dashboard-tab="{tab}"]').click()
            page.evaluate('() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))')
            seen[tab] = page.evaluate(DASHBOARD_PLACE)
        page.locator('#page-dashboard .section-rail').evaluate('el => { el.scrollTop = el.scrollHeight; }')
        scrolled = page.evaluate(DASHBOARD_PLACE)
        print(json.dumps({'dashboard_place': seen, 'scrolled': scrolled, 'band': band, 'engine': engine_ui['engine']}))
        first = next(iter(seen.values()))
        for tab, place in seen.items():
            assert place['position'] != 'absolute', (tab, place)
            assert abs(place['titleX'] - first['titleX']) < 0.5 and abs(place['titleY'] - first['titleY']) < 0.5, (tab, seen)
            assert abs(place['railTop'] - first['railTop']) < 0.5 and place['railTop'] >= place['headerBottom'] - 0.5, (tab, place)
        assert scrolled['railTop'] >= scrolled['headerBottom'] - 0.5, scrolled
    finally:
        page.close()


# Where a section's two columns start: the list's first row (its rail at the top) and the open page's first card.
SECTION_START = """(place) => {
    const root = document.querySelector(`#page-${place}`), rail = root.querySelector('.section-rail');
    const shown = (el) => Boolean(el) && el.getClientRects().length > 0 && el.getBoundingClientRect().height > 0;
    rail.scrollTop = 0;
    const row = [...rail.querySelectorAll('.section-row')].find(shown);
    const pane = [...root.querySelectorAll('.settings-page, .dashboard-panel:not([hidden]) > .dashboard-body')].find(shown);
    const card = pane.scrollTop < 1 ? [...pane.querySelectorAll('.ui-card')].find(shown) : null;
    const lead = [...pane.querySelectorAll('.settings-page-lead')].find(shown);
    return {row: row.getBoundingClientRect().top, start: pane.getBoundingClientRect().top + parseFloat(getComputedStyle(pane).paddingTop),
        card: card ? card.getBoundingClientRect().top : null, lead: lead ? lead.textContent.trim() : null};
}"""
# A row's answer given these words (and the owner's mark when asked): its lines, whether its words are cut, and the
# boxes its end shows (mark, ↗), measured at once.
ROW_WORDS = """([selector, words, mark]) => {
    const row = document.querySelector(selector), answer = row.querySelector('.section-row-answer');
    answer.textContent = words;
    const dot = row.querySelector('.status-mark');
    if (mark) Object.assign(dot.dataset, {shape: 'dot', hue: 'owner'});
    dot.hidden = !mark;
    const box = (el) => { const r = el.getBoundingClientRect(); return {cx: r.x + r.width / 2, top: r.top, bottom: r.bottom}; };
    return {lines: Math.round(answer.getBoundingClientRect().height / parseFloat(getComputedStyle(answer).lineHeight)),
        cut: answer.scrollHeight > answer.clientHeight + 1, wide: answer.scrollWidth > answer.clientWidth + 1,
        end: [...row.querySelector('.section-row-end').children].filter((el) => el.getClientRects().length > 0).map(box),
        height: row.getBoundingClientRect().height};
}"""
TWO_LINES = '99 skills · 10 of 12 MCP servers on · 1 needs sign-in'
MANY_LINES = ' · '.join(['Also on its own and in places'] * 4)
# A long name with no break opportunity at all (no space, slash or hyphen, as a digest): only overflow-wrap wraps it.
UNBROKEN = 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'


@pytest.mark.parametrize('band', [66, 0], ids=['mac-band', 'browser'])
def test_a_sections_first_card_stands_on_its_lists_first_row_and_an_answer_takes_a_second_line(engine_ui, band):
    """Owner 27.11.2026, where the rail is narrowest (240 px): a first-level page of Settings and of Extensions and every
    Dashboard page start with their first card, level with the list's first row, in the Mac window and in a plain browser,
    with no caption line over it; a row's answer takes a second line instead of an ellipsis and stops there, a long
    unbroken name wraps, and the row's mark stands over its ↗ in one column, a mark alone on the same axis; the
    Dashboard opens on Activity, whose words about what it holds read whole."""
    page = _open(engine_ui, 1230, 838)
    frames = '() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))'
    try:
        if band:
            _band(page, band)
        _goto(page, 'settings')
        starts = {}
        for path in ('models', 'accounts', 'permissions', 'agents', 'rules', 'notifications', 'computer'):
            page.locator(f'#page-settings [data-settings-open="{path}"]').click()
            page.locator(f'#page-settings [data-settings-page="{path}"]').wait_for(state='visible')
            page.evaluate(frames)
            starts[f'settings/{path}'] = page.evaluate(SECTION_START, 'settings')
        door = '#page-settings [data-settings-open="page:skills"]'  # a door out: its end holds the ↗
        words = {name: page.evaluate(ROW_WORDS, [door, text, True])
                 for name, text in (('short', '3 skills'), ('two', TWO_LINES), ('many', MANY_LINES), ('unbroken', UNBROKEN))}
        bare = page.evaluate(ROW_WORDS, [door, '3 skills', False])
        alone = page.evaluate(ROW_WORDS, ['#page-settings [data-settings-open="accounts"]', '3 keys', True])  # a mark, no ↗
        _goto(page, 'dashboard')
        first = page.evaluate("""() => [...document.querySelectorAll('#page-dashboard .dashboard-tabs [data-dashboard-tab]')].map((row) => {
            const answer = row.querySelector('.section-row-answer');
            return {tab: row.dataset.dashboardTab, chosen: row.getAttribute('aria-selected') === 'true', words: answer.textContent,
                cut: answer.scrollHeight > answer.clientHeight + 1}; })""")
        for tab in [row['tab'] for row in first]:
            page.locator(f'#page-dashboard [data-dashboard-tab="{tab}"]').click()
            page.evaluate(frames)
            starts[f'dashboard/{tab}'] = page.evaluate(SECTION_START, 'dashboard')
        dashboard = page.evaluate(ROW_WORDS, ['#page-dashboard [data-dashboard-tab="costs"]', MANY_LINES, True])
        _goto(page, 'skills')
        page.locator('#page-skills [data-extensions-open="tools"]').click()
        page.locator('#page-skills [data-settings-page="tools"]').wait_for(state='visible')
        page.evaluate(frames)
        starts['extensions/tools'] = page.evaluate(SECTION_START, 'skills')
        extensions = page.evaluate(ROW_WORDS, ['#page-skills [data-extensions-open="installed"]', TWO_LINES, False])
        print(json.dumps({'starts': starts, 'words': words, 'bare': bare, 'alone': alone, 'dashboard': [first, dashboard],
                          'extensions': extensions, 'band': band, 'engine': engine_ui['engine']}))
        for where, start in starts.items():
            assert abs(start['start'] - start['row']) < 0.5, (where, start)
            # Every page starts with its first card; only Logs' reading list may stand scrolled to its newest entry.
            assert start['card'] is not None or where == 'dashboard/logs', (where, start)
            assert start['card'] is None or abs(start['card'] - start['row']) < 0.5, (where, start)
            assert start['lead'] is None, (where, start)  # a first-level page has no caption line over its first card
        # The answer: a second line instead of an ellipsis, never a third; a short one keeps the row compact.
        assert words['short']['lines'] == 1 and not words['short']['cut'], words
        assert words['two']['lines'] == 2 and not words['two']['cut'], words
        assert words['many']['lines'] == 2 and words['many']['cut'], words
        assert words['unbroken']['lines'] <= 2 and not words['unbroken']['wide'], words
        assert words['two']['height'] > words['short']['height'] == bare['height'], words  # a row grows only with words
        assert dashboard['lines'] == 2 and extensions['lines'] == 2 and not extensions['cut'], (dashboard, extensions)
        # The end is one column: the mark over the ↗, on one centre line.
        mark, arrow = words['short']['end']
        assert abs(mark['cx'] - arrow['cx']) < 1 and mark['bottom'] <= arrow['top'] + 0.5, words['short']
        assert len(bare['end']) == 1, bare  # no mark: the ↗ alone
        # A mark alone (a row that stays in Settings) stands on that same axis, so the list's marks stand in one column.
        assert len(alone['end']) == 1 and abs(alone['end'][0]['cx'] - arrow['cx']) < 1, (alone, words['short'])
        # The Dashboard opens on Activity, first, then Logs; both say whole what they hold.
        assert [(row['tab'], row['chosen']) for row in first[:2]] == [('activity', True), ('logs', False)], first
        assert [row['words'] for row in first[:2]] == ['Running, queued and scheduled work', 'Recorded events and errors'], first
        assert not any(row['cut'] for row in first), first
    finally:
        page.close()


def test_widgets_named_row_in_a_browser_keeps_a_clearance_under_its_name(engine_ui):
    """Without the macOS band Widgets' row is as low as its name needs plus a step of the spacing scale (owner
    27.11.2026 named the place; its cards are not cut against the name's descenders)."""
    page = _open(engine_ui, 1100, 750)
    try:
        _goto(page, 'widgets')
        row = page.evaluate("""() => { const h = document.querySelector('#page-widgets > .app-page-header');
            const t = h.querySelector('.app-page-title').getBoundingClientRect(), b = h.getBoundingClientRect();
            const list = document.querySelector('#page-widgets .widgets-scroll').getBoundingClientRect();
            return {titleBottom: t.bottom, headerBottom: b.bottom, height: b.height, listTop: list.top,
                overflow: getComputedStyle(h).overflowY}; }""")
        print(json.dumps({'widgets_browser_row': row, 'engine': engine_ui['engine']}))
        assert row['listTop'] - row['titleBottom'] >= 8 - 0.5, row
        assert row['height'] < 52 and row['overflow'] == 'visible', row
    finally:
        page.close()


def test_names_a_person_gave_stay_as_written_in_backs_name_after_a_language_change(engine_ui):
    """Back's tooltip and accessible name are composed once from the translated template and the names as written
    (a Project named `Settings`), and the page's own translation pass, with a saved whole-sentence translation that
    would match, never rewrites them after the language changes while the return is owed."""
    page = _open(engine_ui, 1280, 801, seed=_two_projects)
    try:
        _project(page, NAMED_SETTINGS)
        page.evaluate("() => window.dispatchEvent(new CustomEvent('ouro:open-circles'))")
        back = page.locator('#page-circles.active [data-shell-back]')
        back.wait_for(state='visible')
        load = """async (entries) => (await import('/static/modules/i18n.js')).applyPayload({language: 'fr', english: false,
            revision: Object.keys(entries).length, entries})"""
        said = "b => ({aria: b.getAttribute('aria-label'), title: b.title, words: b.querySelector('.shell-back-label')?.textContent || ''})"
        settle = '() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))'
        # A memory with the whole English sentence saved but no template: the template stays English, the name as
        # written, and the saved sentence must not replace it ("Retour à Réglages" would name another place).
        page.evaluate(load, {'Settings': {'text': 'Réglages'}, 'Back to Settings': {'text': 'Retour à Réglages'}})
        page.evaluate(settle)
        without = back.evaluate(said)
        # With the template: the template translated, the name still as written.
        page.evaluate(load, {'Settings': {'text': 'Réglages'}, 'Back to {place}': {'text': 'Retour à {place}'},
                             'Back to Settings': {'text': 'Retour à Réglages'}})
        page.evaluate(settle)
        with_template = back.evaluate(said)
        print(json.dumps({'literal_back_name': [without, with_template], 'engine': engine_ui['engine']}))
        assert without == {'aria': 'Back to Settings', 'title': 'Back to Settings', 'words': 'Settings'}, without
        assert with_template == {'aria': 'Retour à Settings', 'title': 'Retour à Settings', 'words': 'Settings'}, with_template
        # The page's translation pass never reports Back's composed sentence, nor a Project's name, as a missing string.
        page.locator('[data-nav-page="chat"]').click()
        _project(page, PROJECT)
        page.evaluate("() => window.dispatchEvent(new CustomEvent('ouro:open-circles'))")
        page.locator('#page-circles.active [data-shell-back]').wait_for(state='visible')
        page.evaluate(settle)
        misses = page.evaluate("async () => (await import('/static/modules/i18n.js')).pendingMisses()")
        print(json.dumps({'misses_after_return': misses, 'engine': engine_ui['engine']}))
        assert not [m for m in misses if 'Retour' in m or m.startswith('Back to') or PROJECT['name'][:20] in m], misses
    finally:
        page.evaluate("async () => (await import('/static/modules/i18n.js')).applyPayload({language: '', english: true, entries: {}})")
        page.close()


def test_back_points_to_the_inline_start_in_rtl(engine_ui):
    """Back's chevron is mirrored in a right-to-left interface, as the capsule and as the round arrow."""
    page = _open(engine_ui, 1280, 801, seed=_two_projects)
    try:
        _project(page, PROJECT)
        page.evaluate("() => window.dispatchEvent(new CustomEvent('ouro:open-circles'))")
        back = page.locator('#page-circles.active [data-shell-back]')
        back.wait_for(state='visible')
        page.evaluate("() => { document.documentElement.dir = 'rtl'; }")  # as i18n.js writes it for an RTL language
        page.evaluate('() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))')
        glyph = "b => ({dir: document.documentElement.dir, scale: getComputedStyle(b.querySelector('svg')).scale, named: getComputedStyle(b.querySelector('.shell-back-label')).display !== 'none'})"
        capsule = back.evaluate(glyph)
        page.evaluate("() => document.documentElement.style.setProperty('--sidebar-width', '600px')")
        page.set_viewport_size({'width': 860, 'height': 801})
        page.evaluate('() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))')
        round_ = back.evaluate(glyph)
        print(json.dumps({'rtl_back': [capsule, round_], 'engine': engine_ui['engine']}))
        assert capsule == {'dir': 'rtl', 'scale': '-1 1', 'named': True} and round_ == {'dir': 'rtl', 'scale': '-1 1', 'named': False}, (capsule, round_)
    finally:
        page.close()
