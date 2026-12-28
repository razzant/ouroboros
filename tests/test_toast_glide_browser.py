"""Toast motion (DESIGN "Motion"), the shared edge on cut words alone (principle 9) and what a press does: the words
are only words, every toast's × only hides it, and a notification's Open leads to its source (owner 26.11, A).
Uses the real UI on a static-server fixture; never starts the runtime or reads live data."""
from __future__ import annotations

import json
import re
from math import ceil

import pytest

from tests import test_subscription_setup_browser as setup_browser
from tests._notice_churn import CHURN_WATCH
from tests._phone_room_shared import VIEWPORT, history
from tests._shell_navigation import CROWD, NEED, close_place, open_drawer, open_nav, open_project
from tests.settings_browser_helpers import open_settings
from tests.settings_section_helpers import extensions_page, open_extensions, press_extensions
from tests.test_design_system_gate_browser import PROJECTS, rest, save_evidence, seed_page, settle
from tests.test_update_toast_delivery_browser import RECORD, WRITE_RECORD
from tests.ui_clipboard_sink import INSTALL, recorded

subscription_ui = setup_browser.subscription_ui
pytestmark = [pytest.mark.ui_browser]


@pytest.fixture(params=['webkit', 'chromium'])
def toast_ui(request, monkeypatch):
    monkeypatch.setenv('OUROBOROS_UI_BROWSER_ENGINE', request.param)
    ui = request.getfixturevalue('subscription_ui')
    ui['engine'] = request.param
    return ui


def _open(ui, width, height, *, touch=False):
    page = seed_page(ui, width, height, touch=touch)
    page.goto(ui['url'] + '/')
    page.wait_for_selector('#chat-input', state='attached')
    settle(page)
    _settle_room(page)
    return page


def _settle_room(page):
    """The page's own notices (a room's history read, once its answer or failure has landed) are not the stack under
    study: the room's first read settles, then they leave, so every count is the test's own."""
    page.wait_for_function("""() => document.querySelector('#chat-messages')?.dataset.historyHydrated === 'true'
        || document.querySelector('#chat-messages .chat-load-older-btn')?.textContent === 'Retry loading messages'""")
    page.evaluate("() => document.querySelectorAll('#toast-stack .toast').forEach((toast) => toast.dispose())")


# Three toasts, then the first dismissed: the top of the one that was second, frame by frame, until it rests.
GLIDE = """async () => {
    const { showToast } = await import('/static/modules/toast.js');
    const toasts = ['First notice', 'Second notice', 'Third notice'].map((text) => showToast(text, 'info', { ttl: 0 }));
    await new Promise((resolve) => setTimeout(resolve, 400));  // past their own arrival
    const second = toasts[1];
    const tops = [second.getBoundingClientRect().top];
    toasts[0].querySelector('.toast-dismiss').click();
    // The engine's own transition says what the glide is: its time, its curve and where it starts. Held at a few times
    // of its own, the box is read with no clock between the two readings, and then it must run to its end. That holds
    // however few frames a runner paints, and whenever a frame's callback starts (#4656).
    const run = second.getAnimations().find((a) => a.transitionProperty === 'transform');
    let motion = null, ended = null;
    const held = [];
    if (run) {
        motion = { duration: run.effect.getTiming().duration, easing: run.effect.getTiming().easing,
            from: new DOMMatrixReadOnly(run.effect.getKeyframes()[0].transform).m42 };
        run.pause();
        for (const at of [0, 20, 50, 100, 200, 279]) {
            run.currentTime = at;
            held.push({ at, top: second.getBoundingClientRect().top, progress: run.effect.getComputedTiming().progress });
        }
        run.currentTime = 0;
        run.play();
        ended = await Promise.race([run.finished.then(() => 'finished', () => 'cancelled'),
            new Promise((resolve) => setTimeout(() => resolve('still running after 3 s'), 3000))]);
    }
    for (let i = 0; i < 40; i += 1) {
        await new Promise((resolve) => requestAnimationFrame(resolve));
        tops.push(second.getBoundingClientRect().top);
    }
    const root = getComputedStyle(document.documentElement), time = root.getPropertyValue('--motion-close').trim();
    return { tops, held, ended, motion, gone: !toasts[0].isConnected, stack: document.querySelectorAll('#toast-stack .toast').length,
        close: { duration: parseFloat(time) * (/ms$/.test(time) ? 1 : 1000), easing: root.getPropertyValue('--ease-sheet') } };
}"""
# The close motion the design book publishes (docs/DESIGN.md "Motion": `--motion-close`, 280 ms going out).
CLOSE_MS = 280


@pytest.mark.parametrize('reduce', [False, True], ids=['motion', 'reduced'])
def test_a_dismissed_toast_leaves_and_the_one_below_glides_into_its_place(toast_ui, tmp_path, reduce):
    page = _open(toast_ui, 1280, 800)
    if reduce:
        page.emulate_media(reduced_motion='reduce')
    facts = {'engine': toast_ui['engine'], 'reduce': reduce}
    try:
        facts.update(page.evaluate(GLIDE))
    finally:
        save_evidence(tmp_path, f'toast-glide-{toast_ui["engine"]}-{"reduced" if reduce else "motion"}', facts)
        print(json.dumps(facts))
        page.close()
    tops = facts['tops']
    steps = [round(b - a, 2) for a, b in zip(tops, tops[1:])]
    travel = tops[0] - tops[-1]
    assert facts['gone'] and facts['stack'] == 2, facts
    assert travel > 30, ('the one below took the place of the one that left', facts)
    assert all(step <= 0.5 for step in steps), ('it only ever moves up into the place', steps)
    if reduce:
        # The frames below are sampled after any transition has run out, so the engine says whether one ran at all.
        assert not facts['motion'], ('no transition with reduced motion', facts)
        assert sum(1 for step in steps if step < -0.5) <= 1, ('at once with reduced motion', steps)
    else:
        # No jump into the place: the one below runs one transform transition, on the published close motion, from
        # where it stood; held at times of its own it stands on its curve; and it runs to its end. One sampled step
        # says nothing by itself: a runner that drops frames joins several into one (#4656).
        motion, close = facts['motion'], facts['close']
        assert motion, ('the one below glides by a transform transition', facts)
        assert motion['duration'] == close['duration'] == CLOSE_MS \
            and ''.join(motion['easing'].split()) == ''.join(close['easing'].split()), ('on the close motion', motion, close)
        assert abs(motion['from'] - travel) <= 1, ('the glide starts where the notice stood, the whole way', motion, travel)
        progress = [at['progress'] for at in facts['held']]
        assert progress[0] == 0 and progress == sorted(progress) and progress[-1] > 0.99, ('its curve runs the whole way', facts)
        for at in facts['held']:
            assert abs(at['top'] - (tops[-1] + motion['from'] * (1 - at['progress']))) <= 0.5, ('held, it stands on its curve', at, facts)
        assert facts['ended'] == 'finished', ('the glide runs to its end', facts)

# Two kept notices on the page's stack or in a modal dialog's own (toast.js `host`): the first one's arrival frame by
# frame, then its close pressed: what the leaving one is, what a press on the sibling where it now stands reaches (a
# dialog's stack is anchored at its foot, so the leaving one, pinned where it stood, drops onto that place) and where
# the sibling stands at once, then frame by frame (the leaving one's paint, the sibling's place) until it is removed.
ARRIVE_AND_LEAVE = """async (where) => {
    const { showToast } = await import('/static/modules/toast.js');
    const frame = () => new Promise((resolve) => requestAnimationFrame(resolve));
    let host = null;
    if (where === 'dialog') {
        host = document.createElement('dialog');
        Object.assign(host.style, { width: '640px', height: '420px' });
        document.body.append(host);
        host.showModal();
    }
    const show = (text) => showToast(text, 'info', { ttl: 0, haptic: false, host });
    const first = show('The notice that leaves.'), second = show('The notice that stays.');
    const entering = getComputedStyle(first).animationName;
    const arrival = [];
    for (let i = 0; i < 12; i += 1) { arrival.push(first.getBoundingClientRect().top); await frame(); }
    await new Promise((resolve) => setTimeout(resolve, 300));
    const place = first.getBoundingClientRect().toJSON();
    first.querySelector('.toast-dismiss').click();
    const style = getComputedStyle(first);
    const stands = second.getBoundingClientRect();
    const at = document.elementFromPoint(stands.left + stands.width / 2, stands.top + stands.height / 2);
    const leaving = { name: style.animationName, visibility: style.visibility, top: first.getBoundingClientRect().top,
        pressed: first.contains(at), sibling_pressed: second.contains(at), sibling_top: stands.top };
    const departure = [];
    while (first.isConnected && departure.length < 60) {
        departure.push({ visibility: getComputedStyle(first).visibility, sibling_top: second.getBoundingClientRect().top });
        await frame();
    }
    return { entering, arrival, place, leaving, departure, rest: second.getBoundingClientRect().top, gone: !first.isConnected,
        stack: first.closest('.toast-stack')?.className || second.parentElement.className };
}"""


@pytest.mark.parametrize('where', ['page', 'dialog'])
@pytest.mark.parametrize('reduce', [False, True], ids=['motion', 'reduced'])
def test_under_reduced_motion_a_notice_appears_and_leaves_at_once(toast_ui, tmp_path, reduce, where):
    """Under reduced motion a notice neither rises nor sinks: it is there, and once closed it neither shows nor takes a
    press while it waits to be removed, its sibling in its place at once (DESIGN "Motion"). Ordinary motion keeps the
    arrival and the fade."""
    # Measure the sibling's motion in an unobstructed corner, with no history warning to reposition the column.
    page = _room(toast_ui, *WIDE, saved=history([]), touch=False)
    if reduce:
        page.emulate_media(reduced_motion='reduce')
    facts = {'engine': toast_ui['engine'], 'reduce': reduce, 'where': where}
    try:
        facts.update(page.evaluate(ARRIVE_AND_LEAVE, where))
    finally:
        save_evidence(tmp_path, f'toast-motion-{toast_ui["engine"]}-{where}-{"reduced" if reduce else "motion"}', facts)
        page.close()
    leaving, place = facts['leaving'], facts['place']
    assert facts['gone'], ('removed after its short interval', facts)
    assert ('toast-stack--room' in facts['stack']) == (where == 'dialog'), ('the case: the stack under study', facts)
    if reduce:
        assert facts['entering'] == 'none' and leaving['name'] == 'none', ('no arrival and no fade', facts)
        assert max(facts['arrival']) - min(facts['arrival']) < 0.5, ('it does not move as it appears', facts)
        assert leaving['visibility'] == 'hidden', ('closed, it does not show', facts)
        assert leaving['sibling_pressed'] and not leaving['pressed'], ('a press on the sibling is the sibling\'s', facts)
        assert all(step['visibility'] == 'hidden' for step in facts['departure']), ('nor while it awaits removal', facts)
        assert all(abs(step['sibling_top'] - facts['rest']) < 0.5 for step in facts['departure']), ('its sibling at once', facts)
        if where == 'page':
            assert abs(facts['rest'] - place['top']) < 0.5, ('in its place', facts)
    else:
        assert facts['entering'] == 'toast-in' and leaving['name'] == 'toast-out', facts
        assert max(facts['arrival']) - min(facts['arrival']) > 1, ('the case: it rises as it appears', facts)
        assert leaving['visibility'] == 'visible', ('it fades where it stood', facts)


STACK = '#toast-stack'
CLOSE = f'{STACK} .toast-dismiss'
PHONE = (320, 568)
WIDE = (1280, 1000)
CLEAR, ABOVE, BELOW, BOTH = (False, False), (True, False), (False, True), (True, True)


# Inspect actual boxes/paint together. The text may take a mask; its window, glass and controls must not.
STACK_VIEW = """stack => {
    const maskAxisY = (s, prop, fallback) => {
        const raw = (s.getPropertyValue(prop) || s.getPropertyValue(fallback) || '').trim();
        if (!raw) return '';
        const parts = raw.split(/\\s+/);
        return parts[1] ?? parts[0] ?? '';
    };
    const box = (el) => {
        if (!el) return null;
        const { top, bottom, left, right, height } = el.getBoundingClientRect();
        return { top, bottom, left, right, height, mask: getComputedStyle(el).maskImage };
    };
    const stackBox = box(stack);
    const stackCut = stackBox.top + stack.clientTop + stack.clientHeight;
    const toasts = [...stack.querySelectorAll('.toast')].map(toast => {
        const words = toast.querySelector('.toast-words');
        const wordsBox = box(words);
        if (wordsBox) {
            const ws = getComputedStyle(words);
            const posY = maskAxisY(ws, 'mask-position', '-webkit-mask-position')
                || (ws.getPropertyValue('mask-position-y') || ws.getPropertyValue('-webkit-mask-position-y') || '').trim();
            const sizeY = maskAxisY(ws, 'mask-size', '-webkit-mask-size');
            wordsBox.mask_position_y = posY;
            wordsBox.mask_size_y = sizeY;
            wordsBox.mask_end = (posY.endsWith('px') || posY === '0') && sizeY.endsWith('px')
                ? parseFloat(posY) + parseFloat(sizeY) : null;
            wordsBox.measured_cut = stackCut - wordsBox.top;
        }
        return { ...box(toast), words: wordsBox, close: box(toast.querySelector('.toast-dismiss')),
            action: box(toast.querySelector('.toast-action')),
            above: words?.hasAttribute('data-scroll-above'), below: words?.hasAttribute('data-scroll-below') };
    });
    return { ...stackBox, client_height: stack.clientHeight,
        scroll_top: stack.scrollTop, scroll_end: stack.scrollHeight - stack.clientHeight,
        limit: parseFloat(getComputedStyle(stack).maxHeight), role: stack.getAttribute('role'),
        label: stack.getAttribute('aria-label'), view_width: innerWidth, view_height: innerHeight, toasts,
        focused_close: [...stack.querySelectorAll('.toast-dismiss')].indexOf(document.activeElement) };
}"""


def _read(page):
    return page.locator(STACK).evaluate(STACK_VIEW)


def _assert_edges(view, *edges):
    toasts = view['toasts']
    assert [(t['above'], t['below']) for t in toasts] == list(edges), view
    assert view['mask'] == 'none', view
    for toast, edge in zip(toasts, edges):
        assert (toast['words']['mask'] != 'none') == any(edge), view
        assert all(b['mask'] == 'none' for b in (toast, toast['close'], toast['action']) if b), view


def _shown(box, view):
    return (max(0, view['top']) - 0.5 <= box['top'] and box['bottom'] <= min(view['view_height'], view['bottom']) + 0.5
            and -0.5 <= box['left'] and box['right'] <= view['view_width'] + 0.5)


def _scroll(page, top):
    page.locator(STACK).evaluate("(s, top) => s.scrollTo({ top, behavior: 'instant' })", top)
    settle(page)


def _wait_edge(page, end):
    page.wait_for_function("""end => {
        const s = document.getElementById('toast-stack');
        return end ? s.scrollTop >= s.scrollHeight - s.clientHeight - 1 : s.scrollTop === 0;
    }""", arg=end)
    settle(page)


def _two_kept_warnings(page):
    # Two actual Resume results; only their server answers are supplied.
    page.evaluate("""async () => {
        const { resumeTaskAction } = await import('/static/modules/task_control_menu.js');
        for (const id of ['gap-a', 'gap-b']) {
            const rows = Array.from({ length: 20 }, (_, n) => ({ task_id: `${id}-${n}-${'f'.repeat(24)}`,
                reason: 'body_unreadable' }));
            await resumeTaskAction(id, { resume: async () => ({ ok: true, membership_gaps: { count: 23, rows } }) });
        }
    }""")
    page.wait_for_function("""() => {
        const toasts = [...document.querySelectorAll('#toast-stack .toast')];
        // Read each "Resuming" in turn. Below a long warning its time waits until it shows whole.
        toasts.find(el => el.classList.contains('toast-info'))?.scrollIntoView({ block: 'nearest', behavior: 'instant' });
        return toasts.length === 2 && toasts.every(el => el.classList.contains('toast-warn'));
    }""", timeout=15_000)
    _scroll(page, 0)
    rest(page)


@pytest.mark.parametrize('width,height', [PHONE, WIDE], ids=['phone', 'wide'])
def test_two_kept_warnings_are_reached_whole_by_wheel_and_keyboard(toast_ui, tmp_path, width, height):
    page = _room(toast_ui, width, height, saved=history([]), touch=True)
    name = f'toast-reach-{toast_ui["engine"]}-{width}x{height}'
    facts = {}
    try:
        _two_kept_warnings(page)
        facts['corner'] = _bar_corner(page)
        wide = (width, height) == WIDE
        for theme in ('dark', 'light'):
            page.emulate_media(color_scheme=theme)
            page.wait_for_function('(t) => document.documentElement.dataset.theme === t', arg=theme)
            rest(page)
            facts[theme] = start = _read(page)
            _assert_edges(start, CLEAR if wide else BELOW, CLEAR)
            setup_browser.capture(page, f'{name}-{theme}')
        first = start['toasts'][0]
        assert abs(first['top'] - facts['corner']) < 1, facts
        if wide:
            assert start['scroll_end'] == 0 and start['role'] is None, start
            assert all(abs(width - 18 - t['right']) < 0.5 and _shown(t, start) and _shown(t['close'], start)
                       for t in start['toasts']), start
            return
        assert start['bottom'] <= height - 18 + 0.5 and start['scroll_end'] > 0, start
        assert (start['role'], start['label']) == ('region', 'Scrollable notices') and _shown(first['close'], start), start
        page.mouse.move((first['left'] + first['right']) / 2, (first['top'] + start['bottom']) / 2)
        page.mouse.wheel(0, start['scroll_end'] + height)
        _wait_edge(page, True)
        facts['wheel-end'] = end = _read(page)
        _assert_edges(end, CLEAR, ABOVE)  # both notices remain; the last word and its close are in sight
        assert end['toasts'][1]['words']['bottom'] <= end['bottom'] + 0.5 and _shown(end['toasts'][1]['close'], end), end
        setup_browser.capture(page, f'{name}-wheel-end')
        page.mouse.move(1, height / 2)
        page.locator(STACK).focus()
        for key, at_end in (('Home', False), ('End', True), ('Home', False)):
            page.keyboard.press(key)
            _wait_edge(page, at_end)
        words = first['words']
        both = (words['top'] + words['bottom'] - start['top'] - start['bottom']) / 2
        for state, y, edges in (('middle', start['scroll_end'] / 2, (ABOVE, BELOW)), ('both', both, (BOTH, CLEAR))):
            _scroll(page, y)
            facts[state] = _read(page)
            _assert_edges(facts[state], *edges)
        _scroll(page, 0)
        page.locator(CLOSE).first.focus()
        # Safari moves between buttons with Option-Tab.
        page.keyboard.press('Alt+Tab' if toast_ui['engine'] == 'webkit' else 'Tab')
        rest(page)
        facts['focus'] = focused = _read(page)
        assert focused['focused_close'] == 1 and _shown(focused['toasts'][1]['close'], focused), focused
        assert focused['toasts'][1]['close']['mask'] == 'none', focused
        page.keyboard.press('Enter')
        page.locator(CLOSE).last.wait_for(state='visible')
        page.wait_for_function("() => document.querySelectorAll('#toast-stack .toast').length === 1")
        _scroll(page, 0)
        facts['last'] = last = _read(page)
        close = last['toasts'][0]['close']
        assert _shown(close, last), last
        page.mouse.click((close['left'] + close['right']) / 2, (close['top'] + close['bottom']) / 2)
        page.locator(CLOSE).wait_for(state='detached')
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()


def test_the_kept_column_follows_the_window_and_scrolls_from_its_margin(toast_ui, tmp_path):
    page = _open(toast_ui, *PHONE, touch=True)
    facts = {}
    try:
        _two_kept_warnings(page)
        for size, cut in ((PHONE, True), (WIDE, False), (PHONE, True)):
            page.set_viewport_size(dict(zip(('width', 'height'), size)))
            page.locator(f'{STACK}[role="region"]').wait_for(state='attached' if cut else 'detached')
            settle(page)
            view = _read(page)
            facts[f'{size}-{len(facts)}'] = view
            _assert_edges(view, BELOW if cut else CLEAR, CLEAR)
            x = (view['left'] + view['toasts'][0]['left']) / 2
            y = (view['top'] + view['bottom']) / 2
            assert page.locator(STACK).evaluate('(s, [x, y]) => s.contains(document.elementFromPoint(x, y))', [x, y]) == cut
            if cut and len(facts) == 1:
                page.mouse.move(x, y)
                page.mouse.wheel(0, 300)
                page.wait_for_function("() => document.getElementById('toast-stack').scrollTop > 0")
    finally:
        save_evidence(tmp_path, f'toast-follow-{toast_ui["engine"]}', facts)
        page.close()


def test_padding_alone_is_no_scroll_region_cuts_no_word_and_shows_no_edge(toast_ui, tmp_path):
    """Only the shadow's room (the column's bottom padding) running past its end cuts no word: the column is no scroll
    region (no Tab stop, no press taken in its padding; a notice leaves other available controls reachable, owner
    30.11.2026) and wears no edge. Shrunk past the last line of words, it is a region whose words wear the edge."""
    page = _open(toast_ui, *PHONE)
    facts = {}
    try:
        page.evaluate("""async () => {
            const { showToast } = await import('/static/modules/toast.js');
            showToast('The record is still available. '.repeat(36), 'warn', { ttl: 0 });
        }""")
        # Measure once, then resize the window around this same notice. A word-count search confounds font metrics
        # with the real distinction: the shadow reserve can overflow even though every word and control fits.
        rest(page)
        facts['initial'] = initial = _read(page)
        content = initial['bottom'] - initial['top'] + initial['scroll_end']
        padded_height = round(PHONE[1] + content - initial['limit'] - 6)
        page.set_viewport_size({'width': PHONE[0], 'height': padded_height})
        page.locator(f'{STACK}:not([role])').wait_for(state='attached')
        settle(page)
        facts['padded'] = padded = _read(page)
        assert 0 < padded['scroll_end'] <= 11 and _shown(padded['toasts'][0]['words'], padded), padded
        assert padded['role'] is None and padded['scroll_top'] == 0, ('only the shadow overflows: no scroll region', padded)
        _assert_edges(padded, CLEAR)
        # Shrink the window just past the bottom text line, without changing or replacing the warning.
        word_bottom = initial['toasts'][0]['words']['bottom'] - initial['top']
        page.set_viewport_size({'width': PHONE[0], 'height': round(PHONE[1] + word_bottom - initial['limit'] - 20)})
        _scroll(page, 0)
        page.wait_for_selector(f'{STACK} .toast-words[data-scroll-below]')
        facts['cut'] = _read(page)
        _assert_edges(facts['cut'], BELOW)
        _scroll(page, 1e5)
        facts['cut-end'] = _read(page)
        _assert_edges(facts['cut-end'], ABOVE)
        assert facts['cut-end']['toasts'][0]['words']['bottom'] <= facts['cut-end']['bottom'], facts
    finally:
        save_evidence(tmp_path, f'toast-padding-{toast_ui["engine"]}', facts)
        page.close()


def test_a_cut_notice_keeps_its_action_and_close_clear_and_operable(toast_ui, tmp_path):
    page = _open(toast_ui, *PHONE)
    name = f'toast-action-{toast_ui["engine"]}'
    facts = {}
    try:
        page.evaluate("""async () => {
            const { showToast } = await import('/static/modules/toast.js');
            window.started = 0;
            const text = 'The saved work can be started again. '.repeat(46);
            showToast(text, 'warn', { ttl: 0, action: { label: 'Start it', run() { window.started += 1; } } });
        }""")
        rest(page)
        for state, y, edge in (('start', 0, BELOW), ('end', 1e5, ABOVE)):
            _scroll(page, y)
            facts[state] = view = _read(page)
            _assert_edges(view, edge)
            assert _shown(view['toasts'][0]['close'], view), view
        assert _shown(view['toasts'][0]['action'], view), view
        setup_browser.capture(page, f'{name}-end')
        page.get_by_role('button', name='Start it').click()
        page.locator(f'{STACK} .toast').wait_for(state='detached')
        assert page.evaluate('window.started') == 1
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()


def _buttons(toast):
    return toast.get_by_role('button').evaluate_all('nodes => nodes.map(n => n.getAttribute("aria-label") || n.textContent)')


def test_a_timed_hurry_refusal_fades_only_where_its_words_are_cut(toast_ui, tmp_path):
    """A real task-control refusal fills the page's notice stack; a timed notice has its own close too (owner 26.11, A),
    the shared edge fades only its words, and a press on them neither hides it nor leads anywhere."""
    page = _open(toast_ui, *PHONE)
    name = f'toast-timed-{toast_ui["engine"]}'
    facts = {}
    reason = 'The task has not confirmed its current action. ' * 36 + 'Try again after confirmation.'
    try:
        # A refusal as the gateway answers one (task_hurry.py): 409, its words and reason code. A 200 without `ok: true`
        # reads as an unconfirmed acknowledgement (task_control_menu.js hurryTaskAction).
        page.route('**/api/tasks/timed-hurry/hurry', lambda route: route.fulfill(
            status=409, json={'error': reason, 'task_id': 'timed-hurry', 'reason_code': 'cancel_pending'}))
        assert page.evaluate("""async () => {
            const { hurryTaskAction } = await import('/static/modules/task_control_menu.js');
            return hurryTaskAction('timed-hurry');
        }""") is False
        toast = page.locator(f'{STACK} .toast')
        rest(page)
        assert toast.inner_text() == 'Hurry up: refused — ' + reason
        assert toast.get_attribute('role') == 'alert' and _buttons(toast) == ['Dismiss notice']
        facts['cut'] = cut = _read(page)
        setup_browser.capture(page, f'{name}-cut')
        _assert_edges(cut, BELOW)
        assert cut['role'] == 'region' and cut['toasts'][0]['words']['bottom'] > cut['bottom'], cut
        assert _shown(cut['toasts'][0]['close'], cut), cut
        # The refusal has no time running while cut. Give the same notice room to be read before it expires.
        page.set_viewport_size({'width': 2560, 'height': 1440})
        rest(page)
        facts['whole'] = whole = _read(page)
        _assert_edges(whole, CLEAR)
        assert _shown(whole['toasts'][0]['words'], whole), whole
        toast.wait_for(state='detached', timeout=8000)
        page.set_viewport_size(dict(zip(('width', 'height'), PHONE)))
        settle(page)
        assert not page.locator(STACK).get_attribute('role'), 'no scroll region remains after expiry'
        page.evaluate("""async () => (await import('/static/modules/toast.js')).showToast('Saved.', 'ok') && true""")
        rest(page)
        facts['short'] = short = _read(page)
        _assert_edges(short, CLEAR)
        assert short['role'] is None and short['scroll_end'] == 0 and _shown(short['toasts'][0]['words'], short), short
        assert _buttons(toast) == ['Dismiss notice'] and _shown(short['toasts'][0]['close'], short), short
        toast.locator('.toast-words').click()
        page.wait_for_timeout(400)  # past the 180 ms a dismissed notice takes to leave
        facts['after_words_press'] = page.evaluate("""() => [...document.querySelectorAll('#toast-stack .toast')]
            .map(el => ({ hiding: el.classList.contains('is-hiding'), text: el.textContent }))""")
        assert facts['after_words_press'] == [{'hiding': False, 'text': 'Saved.'}], 'a press on the words leaves the notice'
        toast.get_by_role('button', name='Dismiss notice').click()
        toast.wait_for(state='detached')
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()


def test_update_arrival_waits_out_an_overflowing_toast_stack_without_claiming_or_scrolling(toast_ui, tmp_path):
    """Astra 4 / C4: when a retained notice already fills #toast-stack so an arriving update toast would lie wholly
    outside the visible scrollport, the update toast is removed without claiming the SHA or moving the reader's scroll
    position, and reconsiders once space opens."""
    page = _open(toast_ui, *PHONE)
    name = f'toast-update-overflow-{toast_ui["engine"]}'
    facts = {}
    sha_a, sha_b = 'a' * 40, 'b' * 40
    retained_text = 'The task has not confirmed its current action. ' * 40 + 'Keep reading this notice.'
    try:
        page.evaluate(WRITE_RECORD, None)
        facts['step1'] = page.evaluate("""async ([text, shaA]) => {
            const { showToast } = await import('/static/modules/toast.js');
            const { createUpdateAnnouncement } = await import('/static/modules/update_announcement.js');
            window.__testAnnounce = createUpdateAnnouncement({ openUpdates() { window.__openedUpdates = true; } });
            const retained = showToast(text, 'warn', { ttl: 0, haptic: false });
            const stack = document.getElementById('toast-stack');
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            stack.scrollTop = 40;
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            const scrollBefore = stack.scrollTop;
            window.__testAnnounce.sync(shaA, { channel: 'development' });
            await new Promise((r) => setTimeout(r, 80));
            const toasts = [...stack.querySelectorAll('.toast:not(.is-hiding)')];
            return {
                scrollBefore,
                scrollAfter: stack.scrollTop,
                clientHeight: stack.clientHeight,
                retainedHeight: retained.offsetHeight,
                toastCount: toasts.length,
                hasUpdateToast: toasts.some((n) => n.textContent.includes('An update to Ouroboros is available')),
            };
        }""", [retained_text, sha_a])
        facts['step1']['seenRaw'] = page.evaluate(RECORD)
        assert facts['step1']['retainedHeight'] > facts['step1']['clientHeight'], facts
        assert facts['step1']['toastCount'] == 1 and not facts['step1']['hasUpdateToast'], facts
        assert facts['step1']['seenRaw'] == '', 'overflowing stack must not claim the SHA'
        assert facts['step1']['scrollAfter'] == facts['step1']['scrollBefore'] == 40, 'must never move reader scrollTop'

        # Dismissing the retained notice opens space: the deferred update toast mounts visibly and claims sha_a.
        page.locator(f'{STACK} .toast').first.get_by_role('button', name='Dismiss notice').click()
        update_toast = page.locator(f'{STACK} .toast:not(.is-hiding)', has_text='An update to Ouroboros is available')
        update_toast.wait_for(state='visible', timeout=3000)
        rest(page)
        facts['after_dismiss'] = page.evaluate("""async () => {
            const stack = document.getElementById('toast-stack');
            const toast = [...stack.querySelectorAll('.toast:not(.is-hiding)')]
                .find((n) => n.textContent.includes('An update to Ouroboros is available'));
            const s = stack.getBoundingClientRect(), t = toast.getBoundingClientRect();
            return {
                visibleInStack: t.top >= s.top - 1 && t.bottom <= s.bottom + 1,
            };
        }""")
        facts['after_dismiss']['seen'] = json.loads(page.evaluate(RECORD) or '{}')
        assert facts['after_dismiss']['visibleInStack'] is True, facts
        assert sha_a in facts['after_dismiss']['seen'].get('seen', []), facts
        update_toast.get_by_role('button', name='Dismiss notice').click()
        update_toast.wait_for(state='detached')

        # Second build under overflow: an unobstructed peer claims sha_b first; once space opens here, nothing shows.
        page.evaluate("""async ([text, shaB]) => {
            const { showToast } = await import('/static/modules/toast.js');
            showToast(text, 'warn', { ttl: 0, haptic: false });
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            window.__testAnnounce.sync(shaB, { channel: 'development' });
            await new Promise((r) => setTimeout(r, 80));
        }""", [retained_text, sha_b])
        facts['peer_overflow'] = {'unclaimed': sha_b not in page.evaluate(RECORD)}
        page.evaluate(WRITE_RECORD, {'seen': [sha_a, sha_b], 'channels': {'development': sha_b}})
        assert facts['peer_overflow']['unclaimed'] is True, facts
        page.locator(f'{STACK} .toast').first.get_by_role('button', name='Dismiss notice').click()
        page.locator(f'{STACK} .toast').wait_for(state='detached')
        page.wait_for_timeout(150)
        assert page.locator(f'{STACK} .toast').count() == 0, 'peer-claimed SHA must stay silent once space opens'
        page.evaluate("() => window.__testAnnounce?.dispose?.()")
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()


# The in-app notifications through the real notifier and the real stack: a finished task's notice (Main, an addressed
# destination) and Settings' test (no destination). Navigation is recorded, never performed.
NOTIFY = """async (taskId) => {
    const { createNotifier, DEFAULT_NOTIFY_PREFS, NOTIFY_PREFS_KEY } = await import('/static/modules/notifications.js');
    const { showToast } = await import('/static/modules/toast.js');
    const prefs = JSON.stringify({ ...DEFAULT_NOTIFY_PREFS, enabled: true, sound: false });
    window.opened = window.opened || [];
    const notifier = createNotifier({
        storage: { getItem: (key) => (key === NOTIFY_PREFS_KEY ? prefs : null), setItem() {} },
        notificationCtor: undefined, audioContextCtor: null, documentRef: null, hostApi: {}, showToast,
        onActivate: (target) => { window.opened.push(target); },
    });
    const finished = notifier.handleFrame({ role: 'system', system_type: 'task_summary', task_id: taskId },
        { kind: 'chat', isMain: true });
    const test = notifier.test();
    return [finished?.surface, test?.surface];
}"""


WORD_SPAN = """(toast, word) => {
    const text = toast.querySelector('.toast-words').firstChild;
    const range = document.createRange();
    range.setStart(text, text.data.indexOf(word));
    range.setEnd(text, text.data.indexOf(word) + word.length);
    const r = range.getBoundingClientRect();
    return { left: r.left, right: r.right, y: (r.top + r.bottom) / 2 };
}"""


def test_a_notification_opens_its_source_only_from_open_and_its_close_only_hides_it(toast_ui, tmp_path):
    page = _open(toast_ui, *WIDE)
    name = f'toast-notification-open-{toast_ui["engine"]}'
    facts = {}
    finished = page.locator(f'{STACK} .toast', has_text='Task finished')
    tested = page.locator(f'{STACK} .toast', has_text='This is a test notification.')
    opened = lambda: page.evaluate('window.opened')  # noqa: E731
    try:
        assert page.evaluate(NOTIFY, 'toast-open-a') == ['in_app', 'in_app']
        rest(page)
        facts['buttons'] = {'finished': _buttons(finished), 'test': _buttons(tested)}
        assert facts['buttons'] == {'finished': ['Open', 'Dismiss notice'], 'test': ['Dismiss notice']}, facts
        facts['view'] = _read(page)
        setup_browser.capture(page, f'{name}-shown')
        page.evaluate("document.querySelector('#chat-input').value = 'half-typed draft'")
        place = page.evaluate("document.querySelector('[id^=page-].active')?.id")
        span = finished.evaluate(WORD_SPAN, 'finished')
        page.mouse.move(span['left'] + 0.5, span['y'])
        page.mouse.down()
        page.mouse.move(span['right'] - 0.5, span['y'], steps=8)
        page.mouse.up()
        facts['selected'] = page.evaluate('window.getSelection().toString()')
        assert facts['selected'] == 'finished', ('a real mouse drag selects the words', facts)
        finished.locator('.toast-words').click()
        tested.locator('.toast-words').click()
        page.wait_for_timeout(400)
        assert finished.count() == 1 and tested.count() == 1 and opened() == [], 'a press on the words does nothing'
        finished.get_by_role('button', name='Dismiss notice').click()
        tested.get_by_role('button', name='Dismiss notice').click()
        finished.wait_for(state='detached')
        tested.wait_for(state='detached')
        assert opened() == [], 'the close only hides the notice: no navigation'
        assert page.evaluate("document.querySelector('#chat-input').value") == 'half-typed draft', 'nor a draft touched'
        assert page.evaluate("document.querySelector('[id^=page-].active')?.id") == place
        assert page.evaluate(NOTIFY, 'toast-open-b') == ['in_app', 'in_app']
        finished.get_by_role('button', name='Open').click()
        finished.wait_for(state='detached')
        facts['opened'] = opened()
        assert [target.get('isMain') for target in facts['opened']] == [True], facts
        assert tested.count() == 1, 'opening one notice leaves the others'
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()


ROOM_AND_PAGE = """() => {
    const look = (el) => { const s = getComputedStyle(el); return { background: s.backgroundColor, shadow: s.boxShadow,
        border: [s.borderTopWidth, s.borderTopStyle], radius: s.borderTopLeftRadius,
        glass: s.backdropFilter || s.webkitBackdropFilter || '' }; };
    const box = (el) => { const r = el.getBoundingClientRect(); return { top: r.top, bottom: r.bottom, left: r.left, right: r.right }; };
    const room = document.querySelector('#page-chat > .toast-stack--room .toast');
    return { room: look(room), page: look(document.querySelector('#toast-stack .toast')), box: box(room),
        chat: box(document.querySelector('#page-chat')), header: box(document.querySelector('#page-chat .chat-page-header')),
        composer: box(document.querySelector('#page-chat #chat-input-area')),
        buttons: [...room.querySelectorAll('button')].map((b) => b.getAttribute('aria-label') || b.textContent) };
}"""


def test_a_room_notice_keeps_its_place_and_wears_the_same_material_and_close(toast_ui, tmp_path):
    """A room's notice (toast.js `host`) stays above its composer, never in the page's corner, in the same float
    material with the same close as a page notice."""
    page = _open(toast_ui, *WIDE)
    name = f'toast-room-{toast_ui["engine"]}'
    facts = {}
    try:
        page.evaluate("""async () => {
            const { showToast } = await import('/static/modules/toast.js');
            showToast('A room notice keeps to the reading area.', 'info',
                { ttl: 0, haptic: false, host: document.querySelector('#page-chat') });
            showToast('A page notice.', 'info', { ttl: 0, haptic: false });
        }""")
        rest(page)
        facts = page.evaluate(ROOM_AND_PAGE)
        setup_browser.capture(page, name)
        assert facts['room'] == facts['page'] and facts['room']['shadow'] != 'none', facts
        assert facts['room']['border'][0] == '0px' or facts['room']['border'][1] == 'none', facts
        assert facts['buttons'] == ['Dismiss notice'], facts
        assert facts['header']['bottom'] < facts['box']['top'] and facts['box']['bottom'] <= facts['composer']['top'], facts
        middle = lambda b: (b['left'] + b['right']) / 2  # noqa: E731
        assert abs(middle(facts['box']) - middle(facts['chat'])) < 2, ('centred in its room, not in the corner', facts)
        room = page.locator('#page-chat > .toast-stack--room .toast')
        room.locator('.toast-words').click()
        page.wait_for_timeout(400)
        assert room.count() == 1, 'a press on the words leaves the notice'
        room.get_by_role('button', name='Dismiss notice').click()
        room.wait_for(state='detached')
        assert page.locator(f'{STACK} .toast').count() == 1, 'closing the room notice leaves the page notice'
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()


def test_a_toast_close_is_quiet_and_a_finger_reaches_it(toast_ui, tmp_path):
    """Every toast's × is the quiet icon control (no body, no edge on the notice); under a finger its reach is the
    44 px touch minimum and stays inside the notice, so the page column never clips it."""
    page = _open(toast_ui, 390, 844, touch=True)
    name = f'toast-close-reach-{toast_ui["engine"]}'
    facts = {}
    try:
        page.evaluate("""async () => {
            const { showToast } = await import('/static/modules/toast.js');
            showToast('Copied.', 'ok', { ttl: 0 });
        }""")
        rest(page)
        facts = page.locator(f'{STACK} .toast').evaluate("""toast => {
            const close = toast.querySelector('.toast-dismiss');
            const box = (el) => { const r = el.getBoundingClientRect(); return { top: r.top, bottom: r.bottom, left: r.left, right: r.right }; };
            const reach = getComputedStyle(close, '::after');
            const c = box(close), t = box(toast);
            const s = getComputedStyle(toast);
            const hit = (x, y) => document.elementFromPoint(x, y)?.closest('.toast-dismiss') === close;
            const half = parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--touch-target-min')) / 2;
            const cx = (c.left + c.right) / 2, cy = (c.top + c.bottom) / 2;
            return { coarse: matchMedia('(pointer: coarse)').matches, close: c, toast: t, half,
                reach: { top: reach.top, left: reach.left, content: reach.content },
                hits: [hit(cx, cy - half + 1), hit(cx, cy + half - 1), hit(cx - half + 1, cy), hit(cx + half - 1, cy)],
                border: [s.borderTopWidth, s.borderTopStyle], shadow: s.boxShadow, closeBackground: getComputedStyle(close).backgroundColor,
                closeShadow: getComputedStyle(close).boxShadow };
        }""")
        setup_browser.capture(page, f'{name}-phone')
        assert facts['coarse'] and facts['half'] == 22, facts
        assert facts['hits'] == [True, True, True, True], ('a finger reaches the × 22 px from its centre each way', facts)
        assert facts['close']['top'] - 8 >= facts['toast']['top'] - 0.5, facts
        assert facts['close']['right'] + 8 <= facts['toast']['right'] + 0.5, facts
        assert facts['border'][0] == '0px' or facts['border'][1] == 'none', facts
        assert facts['shadow'] != 'none', facts
        assert facts['closeBackground'] == 'rgba(0, 0, 0, 0)' and facts['closeShadow'] == 'none', facts
        page.get_by_role('button', name='Dismiss notice').tap()
        page.locator(f'{STACK} .toast').wait_for(state='detached')
        # The live flow: a finger copies the address in Settings, and a tap on the notice's last glyph is a press on its
        # words: the × reach (8 px past its 28 px) and the engine's snap of a near tap onto a button both end in the gap.
        facts['live'] = _tap_last_glyph_then_the_reach(page, toast_ui['settings'])
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()


# What happened to the one global notice, in order: a click on a close, then the first moment it carries `is-hiding`.
TRACE_CLOSE = """() => {
    window.__closeTrace = [];
    const now = () => performance.now();
    document.addEventListener('click', (event) => {
        if (event.target.closest?.('.toast-dismiss')) window.__closeTrace.push(['click', now()]);
    }, true);
    new MutationObserver(() => {
        if (document.querySelector('#toast-stack .toast.is-hiding') && !window.__closeTrace.some(([kind]) => kind === 'hiding')) {
            window.__closeTrace.push(['hiding', now()]);
        }
    }).observe(document.querySelector('#toast-stack'), { subtree: true, attributes: true, attributeFilter: ['class'] });
}"""

LAST_GLYPH = """toast => {
    const words = toast.querySelector('.toast-words');
    const text = words.firstChild;
    const range = document.createRange();
    range.setStart(text, text.length - 1);
    range.setEnd(text, text.length);
    const g = range.getBoundingClientRect();
    const c = toast.querySelector('.toast-dismiss').getBoundingClientRect();
    const x = (g.left + g.right) / 2, y = (g.top + g.bottom) / 2;
    const at = document.elementFromPoint(x, y);
    return { text: text.data, glyph: { left: g.left, right: g.right, top: g.top, bottom: g.bottom }, x, y,
        under: at?.closest('.toast-dismiss') ? 'close' : at?.closest('.toast-words') ? 'words' : at?.className,
        close: { left: c.left, right: c.right, top: c.top, bottom: c.bottom }, gap: c.left - g.right };
}"""


def _tap_last_glyph_then_the_reach(page, settings):
    settings['_meta'].update(reachability='lan_reachable', recommended_url='http://192.0.2.44:8765', warning='')
    page.evaluate(INSTALL)
    open_settings(page, 'computer')
    page.locator('#page-settings [data-copy-lan-url]').tap()
    toast = page.locator(f'{STACK} .toast', has_text='LAN URL copied.')
    toast.wait_for(state='visible')
    rest(page)
    facts = toast.evaluate(LAST_GLYPH)
    assert recorded(page)['writes'] == ['http://192.0.2.44:8765'], facts
    assert facts['text'] == 'LAN URL copied.' and facts['under'] == 'words', ('the last glyph is words, not the ×', facts)
    page.touchscreen.tap(facts['x'], facts['y'])
    page.wait_for_timeout(400)  # past the 180 ms a dismissed notice takes to leave
    facts['after_glyph'] = page.evaluate("""() => [...document.querySelectorAll('#toast-stack .toast')]
        .map(el => ({ hiding: el.classList.contains('is-hiding'), text: el.textContent }))""")
    assert facts['after_glyph'] == [{'hiding': False, 'text': 'LAN URL copied.'}], ('a tap on the last glyph keeps it', facts)
    c = facts['close']
    # The × is reached from its own edge (22 px from its centre, the near side included), and that hides the notice.
    # The notice is timed (6 s), so detaching alone could be its natural expiry: the page records the × click and the
    # moment the notice starts leaving, and only a click that came first, in the same turn, is the press's doing.
    page.evaluate(TRACE_CLOSE)
    page.touchscreen.tap((c['left'] + c['right']) / 2 - 21, (c['top'] + c['bottom']) / 2)
    toast.wait_for(state='detached')
    facts['trace'] = trace = page.evaluate('window.__closeTrace')
    assert [kind for kind, _ in trace] == ['click', 'hiding'], ('the × press hid it, not the timer', facts)
    assert trace[1][1] - trace[0][1] < 50, ('hidden by that very click', facts)
    return facts


def test_resizing_a_kept_notice_moves_the_fade_with_the_cut_words_below(toast_ui, tmp_path):
    """When the first of two kept global notices grows in a capped column, the second notice's
    cut words shift while stack height stays fixed; their painted mask end must follow the real cut."""
    page = _open(toast_ui, *PHONE)
    name = f'toast-sibling-resize-{toast_ui["engine"]}'
    facts = {}
    short_first = 'First kept notice.'
    longer_first = (
        'First kept notice translated into longer prose that wraps onto several extra lines '
        'and pushes the notice below it further past the edge.'
    )
    long_second = 'Second kept notice continues past the bottom of the column. ' * 14
    try:
        page.evaluate("""async ([firstText, secondText]) => {
            const { showToast } = await import('/static/modules/toast.js');
            showToast(firstText, 'warn', { ttl: 0 });
            showToast(secondText, 'warn', { ttl: 0 });
        }""", [short_first, long_second])
        rest(page)
        facts['before'] = before = _read(page)
        setup_browser.capture(page, f'{name}-before')
        assert before['scroll_end'] > 0, before
        _assert_edges(before, CLEAR, BELOW)
        before_second = before['toasts'][1]['words']
        assert before_second['mask_end'] is not None, before
        assert abs(before_second['mask_end'] - before_second['measured_cut']) <= 1.0, before

        page.evaluate("""text => {
            document.querySelector('#toast-stack .toast .toast-words').textContent = text;
        }""", longer_first)
        rest(page)
        facts['after'] = after = _read(page)
        setup_browser.capture(page, f'{name}-after')
        assert abs(after['height'] - before['height']) < 0.5 and after['client_height'] == before['client_height'], facts
        after_second = after['toasts'][1]['words']
        shift = after_second['top'] - before_second['top']
        facts['shift'] = shift
        assert shift > 32, ('first notice growth must shift the second notice past the 32px fade', facts)
        _assert_edges(after, CLEAR, BELOW)
        assert after_second['mask_end'] is not None, facts
        assert abs(after_second['mask_end'] - after_second['measured_cut']) <= 1.0, (
            'relative painted mask end must match the measured cut after sibling resize', facts,
        )

        page.evaluate("""text => {
            document.querySelector('#toast-stack .toast .toast-words').textContent = text;
        }""", short_first)
        rest(page)
        facts['restored'] = restored = _read(page)
        assert abs(restored['height'] - before['height']) < 0.5, facts
        restored_second = restored['toasts'][1]['words']
        assert abs(restored_second['top'] - before_second['top']) <= 1.0, facts
        _assert_edges(restored, CLEAR, BELOW)
        assert restored_second['mask_end'] is not None, facts
        assert abs(restored_second['mask_end'] - restored_second['measured_cut']) <= 1.0, facts
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()


# Under a finger the close's reach (the touch minimum around its small ×) and the action's never overlap: a press
# anywhere on the visible action, its corners included, runs the action, and the × still takes a press at its centre.
CORNERS = """() => {
    const toast = [...document.querySelectorAll('#toast-stack .toast')].at(-1);
    const action = toast.querySelector('.toast-action'), close = toast.querySelector('.toast-dismiss');
    const a = action.getBoundingClientRect(), c = close.getBoundingClientRect();
    const first = (x, y) => document.elementsFromPoint(x, y)[0];
    const points = [[a.left + 2, a.top + 2], [a.right - 2, a.top + 2], [a.left + 2, a.bottom - 2], [a.right - 2, a.bottom - 2]];
    return {corners: points.map(([x, y]) => action.contains(first(x, y))),
            close: close.contains(first(c.left + c.width / 2, c.top + c.height / 2)),
            coarse: matchMedia('(pointer: coarse)').matches};
}"""


@pytest.mark.parametrize('width', [320, 390])
@pytest.mark.parametrize('words', ['Module failed.', 'A provider refused the request, so the review stays open.'],
                         ids=['short', 'long'])
def test_a_touch_on_the_actions_corner_runs_the_action_never_the_close(toast_ui, width, words):
    page = _open(toast_ui, width, 844, touch=True)
    try:
        page.evaluate("""async (words) => {
            const { showToast } = await import('/static/modules/toast.js');
            showToast(words, 'danger', { ttl: 0, haptic: false, action: { label: 'Open Settings', run() {} } });
        }""", words)
        page.wait_for_timeout(300)
        facts = page.evaluate(CORNERS)
        assert facts['coarse'], facts
        assert all(facts['corners']) and facts['close'], facts
    finally:
        page.close()


# A tap on the notice's last wrapped line above its action (a notification's Open, a recovery's Start it) is a press on
# the words: the action's reach (8 px past its 28 px under a finger) and the engine's snap of a near tap onto a button
# must both end short of that line (owner 26.11, A: the words do nothing). The taps are the glyphs of that line which
# stand over the action, at their middle and just above their foot.
LAST_LINE = """toast => {
    const words = toast.querySelector('.toast-words');
    const text = words.firstChild;
    const glyphs = [...text.data].map((char, i) => {
        const range = document.createRange();
        range.setStart(text, i);
        range.setEnd(text, i + 1);
        return { char, rect: range.getBoundingClientRect() };
    }).filter(({ rect }) => rect.width > 0);
    const foot = Math.max(...glyphs.map(({ rect }) => rect.bottom));
    const line = glyphs.filter(({ rect }) => rect.bottom > foot - 4);
    const a = toast.querySelector('.toast-action').getBoundingClientRect();
    const over = line.filter(({ char, rect }) => char !== ' ' && rect.left + rect.width / 2 > a.left
        && rect.left + rect.width / 2 < a.right);
    const taps = [over[0], over[Math.floor(over.length / 2)], over.at(-1)].flatMap(({ char, rect }) => [
        { char, x: rect.left + rect.width / 2, y: (rect.top + rect.bottom) / 2 },
        { char, x: rect.left + rect.width / 2, y: rect.bottom - 2 }]);
    return { taps, line: line.map(({ char }) => char).join(''),
        onWords: taps.map(({ x, y }) => document.elementFromPoint(x, y)?.closest('.toast-words') === words),
        wrapped: words.getBoundingClientRect().height > 40, gap: a.top - foot };
}"""


@pytest.mark.parametrize('label', ['Open', 'Start it'])
def test_a_tap_on_the_last_line_above_an_action_never_runs_it(toast_ui, tmp_path, label):
    page = _open(toast_ui, 390, 844, touch=True)
    name = f'toast-last-line-{label.replace(" ", "-").lower()}-{toast_ui["engine"]}'
    facts = {}
    show = """async ([text, label]) => {
        const { showToast } = await import('/static/modules/toast.js');
        showToast(text, 'ok', { ttl: 0, action: { label, run() { window.ran += 1; } } });
    }"""
    state = """() => ({ ran: window.ran, toasts: [...document.querySelectorAll('#toast-stack .toast')]
        .map(el => el.classList.contains('is-hiding')) })"""
    toast = page.locator(f'{STACK} .toast')
    try:
        page.evaluate('window.ran = 0')
        page.evaluate(show, ['The report is ready. Should we publish today?', label])
        rest(page)
        facts = toast.evaluate(LAST_LINE)
        setup_browser.capture(page, name)
        assert facts['wrapped'] and all(facts['onWords']), ('every tap point is on the last line of the words', facts)
        for tap in facts['taps']:
            page.touchscreen.tap(tap['x'], tap['y'])
            page.wait_for_timeout(300)  # past the 180 ms a dismissed notice takes to leave
            assert page.evaluate(state) == {'ran': 0, 'toasts': [False]}, ('a tap on the last line did nothing', tap, facts)
        toast.get_by_role('button', name='Dismiss notice').tap()
        toast.wait_for(state='detached')
        assert page.evaluate('window.ran') == 0, 'the × runs nothing'
        page.evaluate(show, ['A second notice.', label])
        rest(page)
        toast.get_by_role('button', name=label, exact=True).tap()
        toast.wait_for(state='detached')
        assert page.evaluate('window.ran') == 1, 'the action itself still runs, and hides the notice'
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()


# A modal makes the page behind it inert: what an action of the photo reader or the small file dialog answers is shown
# inside that modal (chat_media.js, document_reader.js), with the shared close. Nothing here reaches the machine: the
# clipboard is the inert sink (ui_clipboard_sink.py, plus the image `write`) and the desktop file bridge is a stand-in.
MODAL_SETUP = """async () => {
    window.__sink.exec = false;  // the selection copy says no too: only the stand-in answers
    window.clip = { mode: 'ok', link: false, links: [], release: null, error: 'Permission denied' };
    Object.defineProperty(navigator, 'clipboard', { configurable: true, get: () => ({
        write: () => {
            if (window.clip.mode === 'reject') return Promise.reject(new Error(window.clip.error));
            if (window.clip.mode === 'hold') return new Promise((resolve, reject) => { window.clip.release = { resolve, reject }; });
            return Promise.resolve();
        },
        writeText: async (text) => {
            if (!window.clip.link) throw new Error('refused');
            window.clip.links.push(text);
        },
    }) });
    window.bridge = { hold: false, release: null };
    const answer = () => (window.bridge.hold
        ? new Promise((resolve) => { window.bridge.release = resolve; })
        : Promise.resolve({ ok: false, error: 'The desktop refused' }));
    window.pywebview = { api: { open_file_with_default_app: answer, download_file_to_downloads: answer } };
    const { createChatMedia } = await import('/static/modules/chat_media.js');
    const { taskArtifactDownloadUrl } = await import('/static/modules/api_client.js');
    const media = createChatMedia({ chatSessionId: 'modal-notice', durableChatMediaUrl: (s) => s || '',
        formatMsgTime: () => null, senderLabel: () => 'Owner', stampNodeTimestamp: () => {} });
    const root = document.querySelector('#chat-messages');
    const photo = document.createElement('canvas');
    Object.assign(photo, { width: 640, height: 420 });
    const paint = photo.getContext('2d');
    ['#7aa7d9', '#e7b3bd', '#f2d58c', '#8fc7a1'].forEach((colour, i) => {
        paint.fillStyle = colour;
        paint.fillRect((i % 2) * 320, Math.floor(i / 2) * 210, 320, 210);
    });
    root.append(media.buildMediaBubble({ type: 'photo', role: 'assistant', task_id: 't', mime: 'image/png',
        caption: 'Modal photo', image_base64: photo.toDataURL('image/png').split(',')[1],
        download_url: taskArtifactDownloadUrl('modal-task', 'photo.png') }));
    root.append(media.buildDocumentBubble({ type: 'document', role: 'assistant', task_id: 'modal-task',
        filename: 'archive.zip', mime: 'application/zip',
        download_url: taskArtifactDownloadUrl('modal-task', 'archive.zip') }));
    root.lastElementChild.scrollIntoView({ block: 'end' });
    window.media = media;
}"""
MODAL_FACTS = """() => {
    const dialog = document.querySelector('dialog[open]');
    const toast = dialog?.querySelector(':scope > .toast-stack--room .toast');
    const close = toast?.querySelector('.toast-dismiss');
    const box = (el) => { const r = el.getBoundingClientRect(); return { top: r.top, bottom: r.bottom, left: r.left, right: r.right }; };
    const hit = (el) => { const r = el.getBoundingClientRect();
        return el.contains(document.elementFromPoint((r.left + r.right) / 2, (r.top + r.bottom) / 2)); };
    const buttons = [...(dialog?.querySelectorAll('[data-file-action], [data-reader-action]') || [])]
        .filter((el) => el.getClientRects().length);
    return { dialog: dialog?.className || null, text: toast?.querySelector('.toast-words')?.textContent ?? null,
        page: [...document.querySelectorAll('#toast-stack .toast .toast-words')].map((el) => el.textContent),
        closeHit: Boolean(close) && hit(close), covered: buttons.filter((el) => !hit(el)).map((el) => el.textContent.trim()),
        toast: toast ? box(toast) : null, view: [innerWidth, innerHeight] };
}"""
NOTICES = "[...document.querySelectorAll('.toast:not(.is-hiding)')].length"
# A function, never the bare name: Playwright calls an expression that evaluates to a function, which would itself
# answer the held desktop bridge.
HELD = "() => typeof window.bridge.release === 'function'"


def _modal_page(ui, phone, height=None):
    page = _open(ui, *((390, height or 844) if phone else WIDE), touch=phone)
    page.evaluate(INSTALL)
    page.evaluate(MODAL_SETUP)
    rest(page)
    return page


def _press_where_it_is_seen(page, phone):
    """A real press at the notice's visible ×: whatever is on top there takes it, as for the owner."""
    page.locator('.toast').wait_for()
    rest(page)
    box = page.locator('.toast .toast-dismiss').bounding_box()
    x, y = box['x'] + box['width'] / 2, box['y'] + box['height'] / 2
    page.touchscreen.tap(x, y) if phone else page.mouse.click(x, y)
    page.wait_for_timeout(400)


@pytest.mark.parametrize('phone', [False, True], ids=['desktop', 'phone'])
def test_the_photo_readers_copy_answers_inside_it_and_its_close_only_hides_the_notice(toast_ui, tmp_path, phone):
    page = _modal_page(toast_ui, phone)
    name = f'toast-reader-copy-{"phone" if phone else "desktop"}-{toast_ui["engine"]}'
    facts = {}
    press = (lambda loc: loc.tap()) if phone else (lambda loc: loc.click())
    tile = page.locator('#chat-messages .chat-photo-open')
    dialog = page.locator('dialog.document-reader[open]')
    notice = dialog.locator('.toast')
    copy = dialog.locator('[data-reader-action="copy"]')

    def open_reader():
        press(tile)
        dialog.wait_for()
        page.wait_for_function("() => document.querySelector('dialog.document-reader .document-reader-image')?.naturalWidth > 0")

    try:
        # The failure, and the owner's press on the × they see.
        open_reader()
        page.evaluate("window.clip.mode = 'reject'")
        press(copy)
        page.locator('.toast').wait_for()
        rest(page)
        facts['error'] = page.evaluate(MODAL_FACTS)
        setup_browser.capture(page, f'{name}-error')
        _press_where_it_is_seen(page, phone)
        facts['after_close'] = {'reader': dialog.count(), 'notices': page.evaluate(NOTICES)}
        assert facts['after_close'] == {'reader': 1, 'notices': 0}, ('the × hides the notice, the photo stays', facts)
        assert facts['error']['text'] == 'Could not copy image: Permission denied' and facts['error']['page'] == [], facts
        assert facts['error']['closeHit'] and facts['error']['covered'] == [], facts
        # The success, its × reached and pressed from the keyboard; Escape then closes and returns to the photo.
        page.evaluate("window.clip.mode = 'ok'")
        press(copy)
        notice.wait_for()
        facts['success'] = page.evaluate(MODAL_FACTS)
        assert facts['success']['text'] == 'Image copied.' and facts['success']['page'] == [], facts
        tab = 'Alt+Tab' if toast_ui['engine'] == 'webkit' else 'Tab'  # WebKit's plain Tab skips buttons
        copy.focus()
        for _ in range(12):
            if page.evaluate("document.activeElement?.classList.contains('toast-dismiss')"):
                break
            page.keyboard.press(tab)
        assert page.evaluate("document.activeElement?.classList.contains('toast-dismiss')"), 'the × is reached by Tab'
        page.keyboard.press('Enter')
        notice.wait_for(state='detached')
        assert dialog.count() == 1
        page.keyboard.press('Escape')
        dialog.wait_for(state='detached')
        assert page.evaluate("document.activeElement?.classList.contains('chat-photo-open')"), 'focus is back on the photo'
        # Open and Download in the desktop shell that refuses the file: the copy-link handoff is the reader's too.
        page.evaluate("window.clip.link = true")
        open_reader()
        for action in ('open', 'download'):
            press(dialog.locator(f'[data-reader-action="{action}"]'))
            notice.wait_for()
            assert page.evaluate(MODAL_FACTS)['text'] == 'Link copied — open it in your browser.'
            assert page.evaluate(MODAL_FACTS)['page'] == []
            _press_where_it_is_seen(page, phone)
            assert dialog.count() == 1 and page.evaluate(NOTICES) == 0, action
        # Closing takes the notice along.
        press(copy)
        notice.wait_for()
        page.keyboard.press('Escape')
        dialog.wait_for(state='detached')
        assert page.evaluate(NOTICES) == 0
        # A card's own menu is no modal: its answer stays the page's.
        page.evaluate("window.clip.mode = 'ok'")
        press(page.locator('#chat-messages .chat-photo-actions summary'))
        press(page.locator('.chat-photo-menu:not([hidden]) [data-photo-action="copy"]'))
        page.locator(f'{STACK} .toast', has_text='Image copied.').wait_for()
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()


@pytest.mark.parametrize('action,phone', [('open', False), ('download', False), ('download', True)],
                         ids=['open-desktop', 'download-desktop', 'download-phone'])
def test_the_small_file_dialogs_failed_open_or_download_answers_inside_it(toast_ui, tmp_path, action, phone):
    page = _modal_page(toast_ui, phone)
    name = f'toast-file-dialog-{action}-{"phone" if phone else "desktop"}-{toast_ui["engine"]}'
    facts = {}
    press = (lambda loc: loc.tap()) if phone else (lambda loc: loc.click())
    card = page.locator('#chat-messages .chat-file-card')
    dialog = page.locator('dialog.chat-file-dialog[open]')
    notice = dialog.locator('.toast')
    act = dialog.locator(f'[data-file-action="{action}"]')
    close = dialog.locator('[data-file-action="close"]')
    try:
        press(card)
        dialog.wait_for()
        press(act)
        page.locator('.toast').wait_for()
        rest(page)
        facts['error'] = page.evaluate(MODAL_FACTS)
        setup_browser.capture(page, f'{name}-error')
        _press_where_it_is_seen(page, phone)
        assert dialog.count() == 1 and page.evaluate(NOTICES) == 0, ('a failure keeps the dialog; the × hides the notice', facts)
        assert facts['error']['text'] == f'Could not {action} file: The desktop refused', facts
        assert facts['error']['page'] == [] and facts['error']['closeHit'] and facts['error']['covered'] == [], facts
        # Close takes the notice along, and so does a native close (Back, layers.js), whose reopening starts clean.
        press(act)
        notice.wait_for()
        press(close)
        dialog.wait_for(state='detached')
        assert page.evaluate(NOTICES) == 0
        press(card)
        press(act)
        notice.wait_for()
        page.evaluate("document.querySelector('dialog.chat-file-dialog').close()")
        page.wait_for_function(f'() => {NOTICES} === 0')
        # The `close` event is queued, so the dialog is shut before anyone hears it. Reopened in that gap, it starts clean:
        press(card)
        press(act)
        notice.wait_for()
        page.evaluate("""() => { document.querySelector('dialog.chat-file-dialog').close();
            document.querySelector('#chat-messages .chat-file-card').click(); }""")
        page.wait_for_timeout(300)
        assert dialog.count() == 1 and page.locator('dialog .toast').count() == 0, 'the earlier opening\'s notice is gone'
        # and an answer landing in that gap is the page's, never a notice inside the shut dialog.
        page.evaluate('() => { window.bridge.hold = true; window.bridge.release = null; }')
        press(act)
        page.wait_for_function(HELD)
        page.evaluate("""() => { window.bridge.release({ ok: false, error: 'In the gap' });
            document.querySelector('dialog.chat-file-dialog').close(); }""")
        page.locator(f'{STACK} .toast', has_text=f'Could not {action} file: In the gap').wait_for()
        page.evaluate("document.querySelector('#toast-stack .toast').dispose()")
        page.evaluate('window.bridge.hold = false')
        # A held answer that outlives its opening: the same file opened again is a new dialog. A late success leaves it
        # open and a late failure is the page's (waiting there until the dialog closes).
        for ok in (True, False):
            press(card)
            dialog.wait_for()
            page.evaluate('() => { window.bridge.hold = true; window.bridge.release = null; }')
            press(act)
            page.wait_for_function(HELD)
            press(close)
            dialog.wait_for(state='detached')
            press(card)
            dialog.wait_for()
            page.evaluate("ok => window.bridge.release({ ok, error: 'Too late' })", ok)
            page.wait_for_timeout(500)
            facts[f'late-{ok}'] = late = {'dialog': dialog.count(), 'inside': page.locator('dialog .toast').count(),
                'page': page.locator(f'{STACK} .toast .toast-words').all_text_contents()}
            assert late == {'dialog': 1, 'inside': 0, 'page': ['Saved to Downloads: archive.zip' if ok else f'Could not {action} file: Too late']}, facts
            page.evaluate("document.querySelectorAll('#toast-stack .toast').forEach((el) => el.dispose())")
            press(close)
            dialog.wait_for(state='detached')
        # The copy-link handoff succeeds: the dialog closes and the page says so.
        page.evaluate('() => { window.bridge.hold = false; window.clip.link = true; }')
        press(card)
        press(act)
        dialog.wait_for(state='detached')
        page.locator(f'{STACK} .toast', has_text='Link copied').wait_for()
        assert len(page.evaluate('window.clip.links')) == 1
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()


# Behind a modal the page is inert (toast.js): a page or room notice there is painted under the backdrop, where a press
# at its × lands on the backdrop and closes the modal, and its timer runs out unread. It waits for the modal instead.
OUTSIDE = """() => [...document.querySelectorAll('.toast')]
    .filter((el) => !el.closest('dialog') && !el.classList.contains('is-hiding')).map((el) => {
        const close = el.querySelector('.toast-dismiss');
        const r = close.getBoundingClientRect();
        const at = document.elementFromPoint((r.left + r.right) / 2, (r.top + r.bottom) / 2);
        return { text: el.querySelector('.toast-words').textContent, room: Boolean(el.closest('.toast-stack--room')),
            visible: getComputedStyle(el).visibility === 'visible', hit: close.contains(at),
            under: at?.closest('dialog')?.className || at?.id || String(at?.className) };
    })"""
SHOWN = """([text, room]) => import('/static/modules/toast.js').then(({ showToast }) => Boolean(showToast(text, 'warn',
    { ttl: 1500, haptic: false, host: room ? document.querySelector('#page-chat') : null })))"""
# A routed notification through the real notifier: its in-app notice carries Open, which is only recorded here.
ROUTED = """async (taskId) => {
    const { createNotifier, DEFAULT_NOTIFY_PREFS, NOTIFY_PREFS_KEY } = await import('/static/modules/notifications.js');
    const { showToast } = await import('/static/modules/toast.js');
    const prefs = JSON.stringify({ ...DEFAULT_NOTIFY_PREFS, enabled: true, sound: false });
    window.opened = window.opened || [];
    return createNotifier({ storage: { getItem: (key) => (key === NOTIFY_PREFS_KEY ? prefs : null), setItem() {} },
        notificationCtor: undefined, audioContextCtor: null, documentRef: null, hostApi: {}, showToast,
        onActivate: (target) => { window.opened.push(target); } })
        .handleFrame({ role: 'system', system_type: 'task_summary', task_id: taskId }, { kind: 'chat', isMain: true }).surface;
}"""
TTL_NOTICES = "() => [...document.querySelectorAll('.toast .toast-words')].filter((el) => el.textContent.startsWith('Timed')).length"
# The timers of SHOWN's 1.5 s notices that still count down (no other timer of the page has that delay).
TIMERS = """() => {
    const set = window.setTimeout.bind(window);
    const clear = window.clearTimeout.bind(window);
    window.__ttl = new Set();
    window.setTimeout = (fn, ms, ...rest) => {
        if (ms !== 1500) return set(fn, ms, ...rest);
        const id = set(() => { window.__ttl.delete(id); fn(...rest); }, ms);
        window.__ttl.add(id);
        return id;
    };
    window.clearTimeout = (id) => { window.__ttl.delete(id); return clear(id); };
}"""


def _close_reader(page, phone):
    dialog = page.locator('dialog.document-reader[open]')
    if phone:
        dialog.locator('[data-reader-action="close"]').tap()
    else:
        page.keyboard.press('Escape')
    dialog.wait_for(state='detached')


@pytest.mark.parametrize('phone', [False, True], ids=['desktop', 'phone'])
def test_page_and_room_notices_wait_out_a_modal_and_come_back_whole(toast_ui, tmp_path, phone):
    page = _modal_page(toast_ui, phone)
    name = f'toast-hold-{"phone" if phone else "desktop"}-{toast_ui["engine"]}'
    facts = {}
    press = (lambda loc: loc.tap()) if phone else (lambda loc: loc.click())
    dialog = page.locator('dialog.document-reader[open]')
    try:
        page.evaluate(TIMERS)
        page.evaluate(SHOWN, ['Timed page notice, before.', False])
        page.evaluate(SHOWN, ['Timed room notice, before.', True])
        press(page.locator('#chat-messages .chat-photo-open'))
        dialog.wait_for()
        page.evaluate(SHOWN, ['Timed page notice, during.', False])
        assert page.evaluate(ROUTED, 'held-task') == 'in_app'
        rest(page)
        facts['held'] = held = page.evaluate(OUTSIDE)
        setup_browser.capture(page, f'{name}-held')
        assert len(held) == 4 and not any(n['visible'] or n['hit'] for n in held), ('nothing to see or press', facts)
        assert dialog.locator('.toast').count() == 0, 'a page notice is never the modal\'s'
        page.wait_for_timeout(2500)  # past every 1.5 s notice's own time
        assert len(page.evaluate(OUTSIDE)) == 4, ('none ran out behind the modal', facts)
        assert page.evaluate('window.__ttl.size') == 0, ('and nothing counts down while they wait', facts)
        _close_reader(page, phone)
        rest(page)
        facts['back'] = back = page.evaluate(OUTSIDE)
        setup_browser.capture(page, f'{name}-back')
        assert len(back) == 4 and all(n['visible'] and n['hit'] for n in back), ('every notice is back, pressable', facts)
        page.wait_for_timeout(700)  # their time starts afresh when the modal goes
        assert page.evaluate(TTL_NOTICES) == 3 and page.evaluate('window.__ttl.size') == 3, facts
        page.wait_for_function(f'({TTL_NOTICES})() === 0', timeout=4000)
        routed = page.locator(f'{STACK} .toast', has_text='Task finished')
        assert routed.count() == 1 and page.evaluate('window.opened') == [], ('and nothing ran by itself', facts)
        press(routed.get_by_role('button', name='Dismiss notice'))
        routed.wait_for(state='detached')
        assert page.evaluate('window.opened') == []
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()


def test_an_open_dialog_that_is_not_modal_holds_nothing(toast_ui, tmp_path):
    """`show()` and a bare `open` attribute leave the page live: notices stay in sight, pressable and run out."""
    page = _open(toast_ui, *WIDE)
    name = f'toast-plain-dialog-{toast_ui["engine"]}'
    facts = {}
    try:
        page.evaluate(SHOWN, ['Timed notice, before.', False])
        page.evaluate("""() => {
            for (const modal of ['show', 'attribute']) {
                const dialog = document.body.appendChild(document.createElement('dialog'));
                dialog.textContent = modal;
                if (modal === 'show') dialog.show(); else dialog.setAttribute('open', '');
            }
        }""")
        page.evaluate(SHOWN, ['Timed notice, after.', False])
        rest(page)
        facts['beside'] = beside = page.evaluate(OUTSIDE)
        assert page.locator('dialog[open]').count() == 2
        assert [(n['visible'], n['hit']) for n in beside] == [(True, True), (True, True)], facts
        page.wait_for_function(f'({TTL_NOTICES})() === 0', timeout=4000)
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()


def test_of_two_modals_only_the_one_holding_focus_shows_its_notices(toast_ui, tmp_path):
    """No flow stacks two native modals today. If one does, the lower one's notices stay out of sight (their × would
    close the upper one), a guess is never made, and a held notice whose dialog leaves the page is still let go."""
    page = _open(toast_ui, *WIDE)
    name = f'toast-stacked-modals-{toast_ui["engine"]}'
    facts = {}
    try:
        facts = page.evaluate("""async () => {
            const { showToast } = await import('/static/modules/toast.js');
            const frames = () => new Promise((resolve) => setTimeout(resolve, 80));
            const make = (id) => {
                const dialog = document.body.appendChild(document.createElement('dialog'));
                dialog.innerHTML = `<button>${id}</button>`;
                return dialog;
            };
            const seen = (toast) => getComputedStyle(toast).visibility === 'visible';
            const lower = make('lower'), upper = make('upper');
            lower.showModal();
            const low = showToast('Lower.', 'warn', { ttl: 600, host: lower });
            upper.showModal();
            const high = showToast('Upper.', 'warn', { ttl: 0, host: upper });
            await frames();
            const both = [seen(low), seen(high)];
            await new Promise((resolve) => setTimeout(resolve, 900));  // past the lower one's own time
            const waited = low.isConnected;
            document.activeElement.blur();
            showToast('Nobody says which is on top.', 'warn', { ttl: 0 });
            await frames();
            const unknown = [seen(low), seen(high)];
            upper.close();
            await frames();
            const released = seen(low);
            upper.showModal();
            const gone = showToast('Goes with its dialog.', 'warn', { ttl: 300, host: lower });
            lower.remove();
            await new Promise((resolve) => setTimeout(resolve, 900));
            return { both, waited, unknown, released, letGo: gone.parentElement === null };
        }""")
        assert facts == {'both': [False, True], 'waited': True, 'unknown': [False, False], 'released': True,
                         'letGo': True}, facts
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()


@pytest.mark.parametrize('phone', [False, True], ids=['desktop', 'phone'])
def test_a_late_answer_behind_the_next_reader_is_never_a_press_that_closes_it(toast_ui, tmp_path, phone):
    """Close A, open B: A's late Copy refusal and a routed notice are the page's. Neither is shown over B, so nothing of
    theirs can be pressed there (a press on that × would close B); both are shown once B is closed."""
    page = _modal_page(toast_ui, phone)
    name = f'toast-late-behind-next-{"phone" if phone else "desktop"}-{toast_ui["engine"]}'
    facts = {}
    press = (lambda loc: loc.tap()) if phone else (lambda loc: loc.click())
    tile = page.locator('#chat-messages .chat-photo-open')
    dialog = page.locator('dialog.document-reader[open]')
    try:
        press(tile)
        dialog.wait_for()
        page.evaluate("() => { window.clip.mode = 'hold'; window.clip.release = null; }")
        press(dialog.locator('[data-reader-action="copy"]'))
        page.wait_for_function('window.clip.release')
        _close_reader(page, phone)
        press(tile)
        dialog.wait_for()
        page.evaluate("window.clip.release.reject(new Error('Too late'))")
        assert page.evaluate(ROUTED, 'late-task') == 'in_app'
        page.wait_for_function(f"() => document.querySelectorAll('{STACK} .toast').length === 2")
        rest(page)
        facts['behind'] = behind = page.evaluate(OUTSIDE)
        setup_browser.capture(page, f'{name}-behind')
        assert [n['visible'] or n['hit'] for n in behind] == [False, False] and dialog.count() == 1, facts
        assert dialog.locator('.toast').count() == 0, 'never the next opening\'s'
        _close_reader(page, phone)
        rest(page)
        facts['after'] = after = page.evaluate(OUTSIDE)
        assert [n['visible'] and n['hit'] for n in after] == [True, True], facts
        press(page.locator(f'{STACK} .toast', has_text='Could not copy image: Too late').get_by_role('button', name='Dismiss notice'))
        page.wait_for_function(f"() => document.querySelectorAll('{STACK} .toast').length === 1")
        assert page.evaluate('window.opened') == [], facts
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()


# The desktop shell as the app meets it: the bridge announced, so the app's link interceptor stands between the page and
# window.open or a download link. Inline-only media (no address) is saved as bytes through that interceptor.
SHELL = """() => {
    window.shell = { ok: true, external: false, hold: false, release: null };
    const answer = (value) => (window.shell.hold
        ? new Promise((resolve) => { window.shell.release = () => resolve(value()); })
        : Promise.resolve(value()));
    Object.assign(window.pywebview.api, {
        save_bytes_to_downloads: (name) => answer(() => (window.shell.ok
            ? { ok: true, path: `/Users/owner/Downloads/${name}` } : { ok: false, error: 'Disk full' })),
        open_external_url: () => answer(() => ({ ok: window.shell.external })),
    });
    window.dispatchEvent(new Event('pywebviewready'));
}"""
INLINE = """async () => {
    const { mountChatMarkdown } = await import('/static/modules/chat_markdown.js');
    const root = document.querySelector('#chat-messages');
    const photo = document.createElement('canvas');
    Object.assign(photo, { width: 320, height: 200 });
    photo.getContext('2d').fillRect(0, 0, 160, 100);
    root.append(window.media.buildMediaBubble({ type: 'photo', role: 'assistant', task_id: 'inline', mime: 'image/png',
        caption: 'Inline photo', image_base64: photo.toDataURL('image/png').split(',')[1] }));
    root.append(window.media.buildDocumentBubble({ type: 'document', role: 'assistant', task_id: 'inline',
        filename: 'bundle.zip', mime: 'application/zip', file_base64: btoa('inline bytes') }));
    root.append(window.media.buildDocumentBubble({ type: 'document', role: 'assistant', task_id: 'inline',
        filename: 'links.md', mime: 'text/markdown', file_base64: btoa(
            '[Example page](https://example.com/page) and [the file](/api/files/download?path=docs/a.txt)') }));
    const words = document.createElement('div');
    words.id = 'outside-words';
    mountChatMarkdown(words, '[Outside page](https://example.com/outside)');
    root.append(words);
    words.scrollIntoView({ block: 'end' });
}"""


def _inside(page):
    """The notice the open modal hosts, and the page's, as words."""
    page.wait_for_function("() => document.querySelector('.toast:not(.is-hiding)')")
    rest(page)
    return page.evaluate(MODAL_FACTS)


# Every watch of one dialog's `open` that still observes: what a press in a modal may leave behind.
WATCHES = """() => {
    const Native = window.MutationObserver;
    window.__watches = new Set();
    window.MutationObserver = class extends Native {
        observe(target, options) {
            if (target?.tagName === 'DIALOG' && String(options?.attributeFilter) === 'open') window.__watches.add(this);
            return super.observe(target, options);
        }
        disconnect() { window.__watches.delete(this); return super.disconnect(); }
    };
}"""


def _shell_page(ui):
    page = _modal_page(ui, False)
    # The fixture refuses other origins; WebKit's blob: fetch (a shell download reads its own bytes) is not one.
    page.route('**/*', lambda r: r.continue_() if r.request.url.startswith('blob:') else r.fallback())
    page.evaluate(SHELL)
    page.evaluate(INLINE)
    rest(page)
    return page


def _dismiss_inside(page, dialog):
    dialog.locator('.toast').get_by_role('button', name='Dismiss notice').click()
    page.wait_for_function(f'() => {NOTICES} === 0')
    assert dialog.count() == 1, 'the × leaves the dialog open'


def test_inline_only_open_and_download_answer_where_they_were_asked(toast_ui, tmp_path):
    page = _shell_page(toast_ui)
    name = f'toast-inline-only-{toast_ui["engine"]}'
    facts = {}
    inline = page.locator('#chat-messages .chat-gallery-item', has_text='Inline photo')
    dialog = page.locator('dialog.document-reader[open]')

    def open_reader():
        inline.locator('.chat-photo-open').click()
        dialog.wait_for()
        page.wait_for_function("() => document.querySelector('dialog.document-reader .document-reader-image')?.naturalWidth > 0")

    try:
        open_reader()
        for ok, action, words in ((True, 'open', 'Saved to Downloads: download.png'),
                                  (True, 'download', 'Saved to Downloads: image.png'),
                                  (False, 'open', 'Could not save file: Disk full'),
                                  (False, 'download', 'Could not save file: Disk full')):
            page.evaluate('ok => { window.shell.ok = ok; }', ok)
            dialog.locator(f'[data-reader-action="{action}"]').click()
            facts[f'{action}-{ok}'] = seen = _inside(page)
            assert (seen['text'], seen['page'], seen['closeHit']) == (words, [], True), facts
            _dismiss_inside(page, dialog)
        # The answer of an opening that has gone is the page's.
        page.evaluate('() => { window.shell.ok = true; window.shell.hold = true; window.shell.release = null; }')
        dialog.locator('[data-reader-action="download"]').click()
        page.wait_for_function("() => typeof window.shell.release === 'function'")
        page.keyboard.press('Escape')
        dialog.wait_for(state='detached')
        page.evaluate('() => { window.shell.hold = false; window.shell.release(); }')
        page.locator(f'{STACK} .toast', has_text='Saved to Downloads: image.png').wait_for()
        page.evaluate("document.querySelector('#toast-stack .toast').dispose()")
        # No modal: the photo's own menu answers on the page.
        inline.locator('.chat-photo-actions summary').click()
        page.locator('.chat-photo-menu:not([hidden]) [data-photo-action="open"]').click()
        page.locator(f'{STACK} .toast', has_text='Saved to Downloads: download.png').wait_for()
        page.evaluate("document.querySelector('#toast-stack .toast').dispose()")
        # The small file dialog's inline download waits for the desktop bytes owner: a refusal stays in this opening,
        # its × leaves the dialog open, and a retry of the same opening succeeds and closes only it.
        file_dialog = page.locator('dialog.chat-file-dialog[open]')
        zip_card = page.locator('#chat-messages .chat-file-card', has_text='bundle.zip')
        # The bytes owner without a save method: the refusal is this opening's own error, read and dismissed in the
        # dialog (not held on the inert page), and the dialog stays open. Restoring the method lets a later save work.
        page.evaluate('() => { window.__save = window.pywebview.api.save_bytes_to_downloads; '
                      'delete window.pywebview.api.save_bytes_to_downloads; }')
        zip_card.click()
        file_dialog.wait_for()
        file_dialog.locator('[data-file-action="download"]').click()
        file_dialog.locator('.toast').wait_for()
        facts['zip-unavailable'] = seen = _inside(page)
        assert (seen['text'], seen['page'], seen['closeHit'], file_dialog.count()) == (
            "Saving isn't available in the app — open in a browser.", [], True, 1), facts
        _dismiss_inside(page, file_dialog)
        page.evaluate('() => { window.pywebview.api.save_bytes_to_downloads = window.__save; }')
        file_dialog.locator('[data-file-action="close"]').click()
        file_dialog.wait_for(state='detached')
        page.evaluate('() => { window.shell.ok = false; window.shell.hold = true; window.shell.release = null; }')
        zip_card.click()
        file_dialog.wait_for()
        file_dialog.locator('[data-file-action="download"]').click()
        page.wait_for_function("() => typeof window.shell.release === 'function'")
        facts['zip-pending'] = {'dialog': file_dialog.count(), 'held': True}
        page.evaluate('() => { window.shell.hold = false; window.shell.release(); }')
        file_dialog.locator('.toast').wait_for()
        facts['zip-refusal'] = seen = _inside(page)
        assert (seen['text'], seen['page'], seen['closeHit'], file_dialog.count()) == (
            'Could not save file: Disk full', [], True, 1), facts
        _dismiss_inside(page, file_dialog)
        page.evaluate('() => { window.shell.ok = true; }')
        file_dialog.locator('[data-file-action="download"]').click()
        file_dialog.wait_for(state='detached')
        page.locator(f'{STACK} .toast', has_text='Saved to Downloads: bundle.zip').wait_for()
        page.evaluate("document.querySelectorAll('#toast-stack .toast').forEach((el) => el.dispose())")
        # A late success of a closed opening never closes the next opening of the same file.
        page.evaluate('() => { window.shell.hold = true; window.shell.release = null; }')
        zip_card.click()
        file_dialog.wait_for()
        file_dialog.locator('[data-file-action="download"]').click()
        page.wait_for_function("() => typeof window.shell.release === 'function'")
        page.keyboard.press('Escape')
        file_dialog.wait_for(state='detached')
        zip_card.click()
        file_dialog.wait_for()
        page.evaluate('() => { window.shell.hold = false; window.shell.release(); }')
        page.wait_for_timeout(300)
        facts['zip-late'] = {'dialog': file_dialog.count(), 'inside': file_dialog.locator('.toast').count()}
        assert facts['zip-late'] == {'dialog': 1, 'inside': 0}, facts
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()


def test_a_link_pressed_in_a_modal_answers_in_that_modal(toast_ui, tmp_path):
    """A refused external page or file link copies its address and says so where it was pressed: in the reader, in the
    skill sheet (its own link opener too), or, for an opening that has gone, on the page."""
    page = _shell_page(toast_ui)
    name = f'toast-modal-links-{toast_ui["engine"]}'
    facts = {}
    page.evaluate('() => { window.clip.link = true; }')
    card = page.locator('#chat-messages .chat-file-card', has_text='links.md')
    dialog = page.locator('dialog[open]')
    copied = 'Link copied — open it in your browser.'

    def press_link(label, *, link=None):
        if link is None:
            link = dialog.get_by_role('link', name=label).first
        link.click()
        seen = _inside(page)
        facts[label] = seen
        assert (seen['text'], seen['page'], seen['closeHit']) == (copied, [], True), facts
        _dismiss_inside(page, dialog)

    try:
        page.evaluate(WATCHES)
        card.click()
        dialog.wait_for()
        for label in ('Example page', 'the file'):
            press_link(label)
        # Links that open say nothing; however many presses, one opening is watched once.
        page.evaluate('() => { window.shell.external = true; }')
        for _ in range(3):
            dialog.get_by_role('link', name='Example page').click()
        page.wait_for_timeout(200)
        facts['quiet'] = {'notices': page.evaluate(NOTICES), 'watches': page.evaluate('window.__watches.size')}
        assert facts['quiet'] == {'notices': 0, 'watches': 1}, facts
        page.evaluate('() => { window.shell.external = false; }')
        # Held until the reader was closed and opened again: the page's, never the next opening's.
        page.evaluate('() => { window.shell.hold = true; window.shell.release = null; }')
        dialog.get_by_role('link', name='Example page').click()
        page.wait_for_function("() => typeof window.shell.release === 'function'")
        page.keyboard.press('Escape')
        dialog.wait_for(state='detached')
        card.click()
        dialog.wait_for()
        assert page.evaluate('window.__watches.size') == 0, 'the closed opening is watched no longer'
        page.evaluate('() => { window.shell.hold = false; window.shell.release(); }')
        page.wait_for_function(f"() => document.querySelector('{STACK} .toast')")
        assert dialog.locator('.toast').count() == 0, 'never the next opening'
        page.keyboard.press('Escape')
        dialog.wait_for(state='detached')
        page.locator(f'{STACK} .toast', has_text=copied).wait_for(state='visible')
        page.evaluate("document.querySelector('#toast-stack .toast').dispose()")
        # The skill sheet: its own link opener (data-skill-external) and a link of its description.
        page.evaluate("""async () => {
            const { openSkillDetailSheet } = await import('/static/modules/skill_detail_sheet.js');
            openSkillDetailSheet({ item: { id: 'x/demo', name: 'demo', title: 'Demo skill', source_id: 'x',
                source_name: 'Example source', description: 'Read [its notes](https://example.com/notes).',
                author_repo: 'https://github.com/example/demo', category: [] } });
        }""")
        dialog.wait_for()
        # The same repository is linked in the sheet's heading and its body. Inspect and press the body link.
        author_repo = dialog.locator('.skills-sheet-section').filter(
            has=page.get_by_role('heading', name='Author’s repository', exact=True),
        )
        link = author_repo.get_by_role('link', name='example/demo', exact=True)
        assert link.count() == 1, 'one link in the author’s repository section'
        link.locator('span.external-link-mark[aria-hidden="true"] > svg[data-glyph="fluent"]').wait_for(state='visible')
        assert link.locator('svg').count() == 1, 'one SVG on the selected link'
        press_link('example/demo', link=link)
        press_link('its notes')
        assert page.evaluate('window.__watches.size') == 1
        # Closed with a notice still showing, it leaves with the sheet at once, not at its own time in a detached tree.
        dialog.get_by_role('link', name='its notes').click()
        _inside(page)
        page.evaluate("() => { window.__shown = document.querySelector('dialog[open] .toast'); }")
        dialog.get_by_role('button', name='Close').click()
        dialog.wait_for(state='detached')
        assert page.evaluate('window.__shown.parentNode === null'), 'the notice left with its sheet'
        assert page.evaluate('window.__watches.size') == 0
        # Outside a modal the page says it, as before.
        page.locator('#outside-words a').click()
        page.locator(f'{STACK} .toast', has_text=copied).wait_for(state='visible')
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()


# --- What blocks the page without being a <dialog>: the confirmation and the phone's Model sheet (owner 26.11, A) ---------
# Their backdrop and scrim lie over the page's stack (computed z-index 1100 and 1199 against the stack's 120), so a press at
# a page notice's × lands on them: it cancels the question or closes the sheet, and the notice's time runs out unread.
# They hold the page's notices as a modal dialog does; what a press inside the sheet answers stands in the sheet.
CONFIRM = """async () => {
    const { openConfirmDialog } = await import('/static/modules/confirm_dialog.js');
    window.confirmed = null;
    openConfirmDialog({ title: 'Forget this local answer?', body: 'It leaves this browser only.', confirmLabel: 'Forget' })
        .then((value) => { window.confirmed = value; });
}"""
# Every notice there is, where it stands, whether it can be seen and whether a press at its × reaches it.
TOASTS = """() => [...document.querySelectorAll('.toast:not(.is-hiding)')].map((toast) => {
    const close = toast.querySelector('.toast-dismiss');
    const r = close.getBoundingClientRect();
    const at = document.elementFromPoint((r.left + r.right) / 2, (r.top + r.bottom) / 2);
    const sheet = toast.closest('.model-sheet');
    const box = sheet?.getBoundingClientRect();
    return { text: toast.querySelector('.toast-words').textContent,
        where: toast.closest('#toast-stack') ? 'page' : sheet ? 'sheet' : toast.closest('dialog') ? 'dialog' : 'room',
        visible: getComputedStyle(toast).visibility === 'visible', hit: close.contains(at),
        under: at ? (at.id || String(at.className).slice(0, 48)) : null, box: [r.left, r.top, r.right, r.bottom].map(Math.round),
        inSheet: box ? r.left >= box.left && r.right <= box.right && r.top >= box.top && r.bottom <= box.bottom : null };
})"""
# A notice's own six seconds are stretched where a case reads it across slow steps (a screenshot on a loaded machine): the
# case is about where a notice stands and what its × does, not how long it lasts.
STRETCH = "() => { const set = window.setTimeout.bind(window); window.setTimeout = (fn, ms, ...rest) => set(fn, ms === 6000 ? 120000 : ms, ...rest); }"
KEPT = """(text) => import('/static/modules/toast.js').then(({ showToast }) => Boolean(showToast(text, 'warn', { ttl: 0, haptic: false })))"""
SHEET = """() => ({ sheet: Boolean(document.querySelector('.ui-popup.model-sheet')), scrim: Boolean(document.querySelector('.model-sheet-scrim')),
    bottom: document.querySelector('.ui-popup.model-sheet')?.dataset.sheet || null })"""
SHEET_GONE = "() => !document.querySelector('.ui-popup.model-sheet')"
CONFIRM_OPEN = '.confirm-dialog'


def _press_at(page, box, phone):
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    page.touchscreen.tap(x, y) if phone else page.mouse.click(x, y)
    page.wait_for_timeout(300)


@pytest.mark.parametrize('phone', [False, True], ids=['desktop', 'phone'])
def test_a_page_notice_waits_out_a_confirmation_instead_of_cancelling_it(toast_ui, tmp_path, phone):
    page = _open(toast_ui, *((390, 844) if phone else WIDE), touch=phone)
    name = f'toast-confirm-{"phone" if phone else "desktop"}-{toast_ui["engine"]}'
    facts = {}
    press = (lambda loc: loc.tap()) if phone else (lambda loc: loc.click())
    try:
        page.evaluate(TIMERS)
        page.evaluate(SHOWN, ['Timed page notice, before.', False])
        page.evaluate(CONFIRM)
        page.locator(CONFIRM_OPEN).wait_for()
        rest(page)
        facts['held'] = held = page.evaluate(OUTSIDE)
        setup_browser.capture(page, f'{name}-held')
        assert len(held) == 1 and not (held[0]['visible'] or held[0]['hit']), ('no × to see or press over the question', facts)
        page.wait_for_timeout(2300)  # past its own 1.5 s
        assert len(page.evaluate(OUTSIDE)) == 1 and page.evaluate('window.__ttl.size') == 0, ('its time waits too', facts)
        assert page.evaluate('window.confirmed') is None, 'the question is still asked'
        press(page.locator(f'{CONFIRM_OPEN} [data-confirm-cancel]'))
        page.wait_for_function('() => window.confirmed === false')
        rest(page)
        facts['back'] = back = page.evaluate(OUTSIDE)
        counting = page.evaluate('window.__ttl.size')  # read before the screenshot: it has only 1.5 s
        setup_browser.capture(page, f'{name}-back')
        assert len(back) == 1 and back[0]['visible'] and back[0]['hit'], ('back, whole, pressable', facts)
        assert counting == 1, ('its time starts afresh when the question goes', facts)
        press(page.locator(f'{STACK} .toast').get_by_role('button', name='Dismiss notice'))
        page.wait_for_function(f'() => {NOTICES} === 0')
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()


def test_a_hidden_peer_backdrop_keeps_holding_page_notices_through_its_confirmation(toast_ui, tmp_path):
    page = _open(toast_ui, *WIDE)
    name = f'toast-peer-hidden-{toast_ui["engine"]}'
    facts = {}
    try:
        page.evaluate(TIMERS)
        page.evaluate(SHOWN, ['Timed page notice, before.', False])
        page.evaluate("""async () => {
            const { openIntroduction } = await import('/static/modules/peer_intro.js');
            window.__revoked = 0;
            openIntroduction({ link: { linkId: 'l1', placeId: 'p1', code: '123456', name: 'Peer', seed: 'peer' },
                api: { revokeLink: async () => { window.__revoked += 1; return { revokedAt: 'now' }; },
                    readLink: async () => null }, onChanged: () => {} });
        }""")
        page.locator('.peer-intro-backdrop').wait_for()
        rest(page)
        facts['opened'] = page.evaluate(OUTSIDE)
        assert len(facts['opened']) == 1 and not (facts['opened'][0]['visible'] or facts['opened'][0]['hit']), facts
        page.locator('[data-intro-differ]').click()
        page.locator(CONFIRM_OPEN).wait_for()
        page.locator('[data-confirm-cancel]').click()
        page.locator(CONFIRM_OPEN).wait_for(state='detached')
        page.wait_for_timeout(100)
        facts['back'] = back = page.evaluate(OUTSIDE)
        assert len(back) == 1 and not (back[0]['visible'] or back[0]['hit']), ('still held after Back', facts)
        assert page.evaluate('window.__ttl.size') == 0 and page.evaluate('window.__revoked') == 0, facts
        assert page.locator('.peer-intro-backdrop').is_visible(), 'the backdrop returned'
        page.wait_for_timeout(1700)
        assert page.evaluate(TTL_NOTICES) == 1 and page.evaluate('window.__ttl.size') == 0, ('its time never ran out', facts)
        page.keyboard.press('Escape')
        page.locator('.peer-intro-backdrop').wait_for(state='detached')
        rest(page)
        facts['released'] = released = page.evaluate(OUTSIDE)
        assert len(released) == 1 and released[0]['visible'] and released[0]['hit'], facts
        assert page.evaluate('window.__ttl.size') == 1, ('its time starts only when both surfaces are gone', facts)
        # A portal that stays hidden is not a blocker: with nothing else over the page it must hold no notice.
        facts['stays-hidden'] = page.evaluate("""async () => {
            const { showToast } = await import('/static/modules/toast.js');
            const portal = document.createElement('div');
            portal.setAttribute('aria-modal', 'true');
            portal.hidden = true;
            document.body.appendChild(portal);
            const toast = showToast('Over a portal that stays hidden.', 'warn', { ttl: 0, haptic: false });
            const held = toast.closest('.toast-stack').hasAttribute('data-held');
            toast.dispose();
            portal.remove();
            return held;
        }""")
        assert facts['stays-hidden'] is False, ('a portal that stays hidden holds no page notice', facts)
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()


# The real composer's Model capsule on the static page: its catalog and Main answered, its two writes the test's.
MODEL = {'model': 'claudexor::codex=gpt-6-astra', 'use_local': False}


def _model_catalog():
    codex = lambda model: {'provider_id': 'claudexor', 'provider': 'Codex', 'source_id': 'codex', 'id': model, 'name': model,  # noqa: E731
                           'value': f'claudexor::codex={model}', 'credential_profile_id': 'home', 'availability': 'available'}
    # Its transport carries Ultrafast, so the strip offers it (an attempt nothing confirms).
    return {'model_sources': [{'id': 'codex', 'label': 'Codex', 'credentialHarness': 'codex',
                               'processingPreferences': ['standard', 'fast', 'ultrafast']}], 'errors': [],
            'items': [codex('gpt-6-astra'), codex('gpt-6.1-sol')]}


class ModelWrites:
    """What the two writes of a Model sheet answer: refuse (the default), or wait until the test lets the answer go."""

    def __init__(self):
        self.tier = 'refuse'
        self.pin = 'refuse'
        self.held = []
        self.sent = []

    def tiers(self, route):
        self.sent.append(route.request.post_data_json)
        if self.tier == 'hold':
            self.held.append(route)
        else:
            route.fulfill(status=500, json={'ok': False, 'error': 'The server could not save the tier.'})

    def pins(self, route):
        if route.request.method == 'GET':
            route.fulfill(json={'model_recents': [], 'model_pins': []})
        elif self.pin == 'hold':
            self.held.append(route)
        else:
            route.fulfill(status=500, json={'ok': False, 'error': 'The pins could not be saved.'})


def _model_page(ui, width, height, *, touch, writes, older=False):
    page = seed_page(ui, width, height, touch=touch)
    state = {'supervisor_ready': True, 'active_chat_activities': [], 'projects': PROJECTS, 'main_route': MODEL,
             'project_chat_ids': [p['chat_id'] for p in PROJECTS], 'processing_tiers': {'main': '', 'default': 'standard'}}
    # CLIENT_CONTRACT §9: a server that keeps the Main chat's own model and tier names `main_chat`; a body without it is an
    # older server's (`older`), which the capsule sends nothing to.
    if not older:
        state['main_chat'] = {'model_choice': {'kind': 'main'}, 'processing_choice': ''}
    page.route(re.compile(r'/api/state(\?.*)?$'), lambda route: route.fulfill(json=state))
    page.route('**/api/model-catalog*', lambda route: route.fulfill(json=_model_catalog()))
    page.route('**/api/ui/preferences', writes.pins)
    page.route('**/api/owner/chat-processing', writes.tiers)
    page.add_init_script(f'({STRETCH})()')
    page.goto(ui['url'] + '/')
    page.wait_for_selector('#chat-input', state='attached')
    settle(page)
    _settle_room(page)
    return page


def _open_sheet(page, phone):
    page.locator('#chat-model-mode .chat-model-head').tap() if phone else page.locator('#chat-model-mode .chat-model-head').click()
    page.locator('.ui-popup.model-sheet .model-tier-seg[data-tier="fast"]').wait_for()
    page.locator('.ui-popup.model-sheet .chat-model-pin').first.wait_for()
    rest(page)


def _of(facts, where):
    return [fact for fact in facts if fact['where'] == where]


def test_the_phones_model_sheet_answers_a_tier_and_a_pin_inside_it_and_holds_the_page_notice(toast_ui, tmp_path):
    writes = ModelWrites()
    page = _model_page(toast_ui, 390, 844, touch=True, writes=writes)
    name = f'toast-model-sheet-{toast_ui["engine"]}'
    facts = {}
    sheet = page.locator('.ui-popup.model-sheet')
    try:
        page.evaluate(KEPT, 'Earlier page notice.')
        _open_sheet(page, True)
        facts['opened'] = opened = page.evaluate(TOASTS)
        setup_browser.capture(page, f'{name}-held')
        assert page.evaluate(SHEET)['bottom'] == 'bottom' and page.evaluate(SHEET)['scrim'], 'the phone\'s bottom sheet over its scrim'
        assert [(n['where'], n['visible'], n['hit']) for n in opened] == [('page', False, False)], ('nothing to press under the scrim', facts)
        # A tier the server refuses: said in the sheet, where it is pressed and can be read, its × pressed by a finger.
        sheet.locator('.model-tier-seg[data-tier="fast"]').tap()
        sheet.locator('.toast').wait_for()
        rest(page)
        facts['tier'] = tier = page.evaluate(TOASTS)
        setup_browser.capture(page, f'{name}-tier')
        assert [(n['where'], n['text'], n['visible'], n['hit'], n['inSheet']) for n in _of(tier, 'sheet')] == [
            ('sheet', 'The server could not save the tier.', True, True, True)], ('said in the sheet, pressable', facts)
        assert [(n['visible'], n['hit']) for n in _of(tier, 'page')] == [(False, False)], facts
        assert writes.sent == [{'processing': 'fast', 'scope': 'main_chat'}], 'the Main chat\'s own tier, named by its scope'
        _press_at(page, _of(tier, 'sheet')[0]['box'], True)
        assert page.evaluate(NOTICES) == 1 and page.evaluate(SHEET)['sheet'], ('the × hid the notice and nothing else', facts)
        # A Pin the server refuses answers the same way.
        sheet.locator('.chat-model-pin').first.tap()
        sheet.locator('.toast').wait_for()
        rest(page)
        facts['pin'] = pin = page.evaluate(TOASTS)
        assert [(n['text'], n['visible'], n['hit'], n['inSheet']) for n in _of(pin, 'sheet')] == [
            ('The pins could not be saved.', True, True, True)], facts
        _press_at(page, _of(pin, 'sheet')[0]['box'], True)
        assert _of(page.evaluate(TOASTS), 'sheet') == [] and page.evaluate(SHEET)['sheet'], facts
        # The keyboard: the × is reached by Tab and pressed; the sheet keeps the focus (and its trap) and takes the notice
        # along when it closes, its timer with it.
        sheet.locator('.chat-model-pin').first.tap()
        sheet.locator('.toast').wait_for()
        page.evaluate("() => { window.__said = document.querySelector('.model-sheet .toast'); }")
        page.evaluate("() => document.querySelector('.model-sheet .toast .toast-dismiss').focus()")
        page.keyboard.press('Enter')
        page.wait_for_function('() => !document.querySelector(".model-sheet .toast")')
        facts['kept'] = kept = page.evaluate("() => document.querySelector('.ui-popup.model-sheet').contains(document.activeElement)")
        assert kept, ('the focus stays in the sheet, so its Tab trap still holds', facts)
        sheet.locator('.chat-model-pin').first.tap()
        sheet.locator('.toast').wait_for()
        page.evaluate("() => { window.__said = document.querySelector('.model-sheet .toast'); }")
        # Closing gives the page its notice back, whole, and takes what the sheet hosted.
        page.keyboard.press('Escape')
        page.wait_for_function(SHEET_GONE)
        rest(page)
        assert page.evaluate('window.__said.parentNode === null'), 'the notice, its timer and its listener left with the sheet'
        facts['closed'] = closed = page.evaluate(TOASTS)
        assert [(n['where'], n['visible'], n['hit']) for n in closed] == [('page', True, True)], facts
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()


def test_the_question_before_main_takes_ultrafast_answers_inside_the_sheet_it_leaves_open(toast_ui, tmp_path):
    """The Main chat's Ultrafast is asked for Main's account as the settings name it, with the sheet still open: where
    they could not be read nothing is asked or sent, and that is said in the sheet."""
    writes = ModelWrites()
    page = _model_page(toast_ui, 390, 844, touch=True, writes=writes)
    page.route('**/api/settings', lambda route: route.fulfill(status=500, json={'error': 'The settings could not be read.'}))
    name = f'toast-model-sheet-ultrafast-{toast_ui["engine"]}'
    facts = {}
    sheet = page.locator('.ui-popup.model-sheet')
    try:
        page.evaluate(KEPT, 'Earlier page notice.')
        page.locator('#chat-model-mode .chat-model-head').tap()
        sheet.locator('.model-tier-seg[data-tier="ultrafast"]').wait_for()
        rest(page)
        sheet.locator('.model-tier-seg[data-tier="ultrafast"]').tap()
        sheet.locator('.toast').wait_for()
        rest(page)
        facts['ultrafast'] = seen = page.evaluate(TOASTS)
        setup_browser.capture(page, name)
        said = _of(seen, 'sheet')
        assert [(n['visible'], n['hit'], n['inSheet']) for n in said] == [(True, True, True)], ('said where it was asked', facts)
        assert 'account or this connection is not read yet' in said[0]['text'], facts
        assert page.evaluate(SHEET)['sheet'] and [(n['visible'], n['hit']) for n in _of(seen, 'page')] == [(False, False)], facts
        assert not page.locator(CONFIRM_OPEN).count() and writes.sent == [], ('nothing was asked, nothing was sent', facts)
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()


@pytest.mark.parametrize('act', ['tier', 'pin'])
def test_a_tier_or_a_pin_refused_after_the_sheet_went_is_the_pages_never_a_later_sheets(toast_ui, tmp_path, act):
    writes = ModelWrites()
    setattr(writes, act, 'hold')
    page = _model_page(toast_ui, 390, 844, touch=True, writes=writes)
    name = f'toast-model-sheet-late-{act}-{toast_ui["engine"]}'
    facts = {}
    sheet = page.locator('.ui-popup.model-sheet')
    try:
        _open_sheet(page, True)
        (sheet.locator('.model-tier-seg[data-tier="fast"]') if act == 'tier' else sheet.locator('.chat-model-pin').first).tap()
        page.wait_for_timeout(300)
        assert len(writes.held) == 1, 'the save is on its way'
        page.keyboard.press('Escape')
        page.wait_for_function(SHEET_GONE)
        _open_sheet(page, True)  # the next opening, of the same capsule
        writes.held.pop().fulfill(status=500, json={'ok': False, 'error': 'Too late.'})
        page.wait_for_timeout(500)
        facts['late'] = late = page.evaluate(TOASTS)
        assert [(n['where'], n['text']) for n in late] == [('page', 'Too late.')], ('the page\'s, not the next sheet\'s', facts)
        assert [(n['visible'], n['hit']) for n in late] == [(False, False)], ('and it waits behind the next sheet\'s scrim', facts)
        page.keyboard.press('Escape')
        page.wait_for_function(SHEET_GONE)
        rest(page)
        facts['after'] = after = page.evaluate(TOASTS)
        assert [(n['where'], n['visible'], n['hit']) for n in after] == [('page', True, True)], facts
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()


def test_a_tier_pressed_against_an_older_server_is_refused_in_the_phones_sheet(toast_ui, tmp_path):
    """A state body without `main_chat` is an older server's: the tier is sent nowhere, and the sheet it was pressed in,
    which stays open over the held page, is where that is said."""
    writes = ModelWrites()
    page = _model_page(toast_ui, 390, 844, touch=True, writes=writes, older=True)
    name = f'toast-model-sheet-older-{toast_ui["engine"]}'
    facts = {}
    sheet = page.locator('.ui-popup.model-sheet')
    try:
        _open_sheet(page, True)
        sheet.locator('.model-tier-seg[data-tier="fast"]').tap()
        sheet.locator('.toast').wait_for()
        rest(page)
        facts['older'] = seen = page.evaluate(TOASTS)
        setup_browser.capture(page, name)
        assert [(n['where'], n['visible'], n['hit'], n['inSheet']) for n in seen] == [('sheet', True, True, True)], facts
        assert seen[0]['text'].startswith('Ouroboros is running an older version than this window'), facts
        assert writes.sent == [] and page.evaluate(SHEET)['sheet'], ('nothing was sent, and the sheet stays', facts)
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()


def test_the_desktops_model_popover_blocks_nothing_and_says_its_failure_on_the_page(toast_ui, tmp_path):
    writes = ModelWrites()
    page = _model_page(toast_ui, *WIDE, touch=False, writes=writes)
    name = f'toast-model-popover-{toast_ui["engine"]}'
    facts = {}
    try:
        page.evaluate(KEPT, 'Earlier page notice.')
        _open_sheet(page, False)
        assert page.evaluate(SHEET) == {'sheet': True, 'scrim': False, 'bottom': None}, 'a popover: no scrim, no modal'
        facts['opened'] = opened = page.evaluate(TOASTS)
        assert [(n['where'], n['visible'], n['hit']) for n in opened] == [('page', True, True)], ('still live beside it', facts)
        page.locator('.ui-popup.model-sheet .model-tier-seg[data-tier="fast"]').click()
        page.locator(f'{STACK} .toast', has_text='could not save the tier').wait_for()
        facts['tier'] = tier = page.evaluate(TOASTS)
        assert sorted((n['where'], n['visible'], n['hit']) for n in tier) == [('page', True, True)] * 2, facts
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()


@pytest.mark.parametrize('origin', ['composer', 'card'], ids=['composer', 'card'])
def test_a_page_toast_close_leaves_the_desktop_model_sheet_open(toast_ui, tmp_path, origin):
    writes = ModelWrites()
    page = _model_page(toast_ui, *WIDE, touch=False, writes=writes)
    name = f'toast-model-popover-close-{origin}-{toast_ui["engine"]}'
    facts = {}
    sheet = page.locator('.ui-popup.model-sheet')

    def open_sheet():
        if origin == 'card':
            if not page.locator('.card-model-fact').count():
                page.evaluate(CARD)
            page.locator('.card-model-fact').first.click()
        else:
            _open_sheet(page, False)
        sheet.locator('.chat-model-pin').first.wait_for()

    try:
        open_sheet()
        for step, press in (('mouse', lambda close: close.click()),
                            ('keyboard', lambda close: (close.focus(), page.keyboard.press('Enter')))):
            sheet.locator('.chat-model-pin').first.click()
            notice = page.locator(f'{STACK} .toast', has_text='pins could not be saved')
            notice.wait_for()
            setup_browser.capture(page, f'{name}-{step}')
            press(notice.get_by_role('button', name='Dismiss notice'))
            notice.wait_for(state='detached')
            facts[step] = {'sheet': sheet.count(), 'notices': page.evaluate(NOTICES)}
            assert facts[step]['sheet'] == 1, ('the × hid only the notice', facts)
        # The other press, in the opening the × left standing: an ordinary one outside closes the sheet.
        page.mouse.click(10, 10)
        page.wait_for_function(SHEET_GONE)
        facts['outside'] = True
        open_sheet()
        page.keyboard.press('Escape')
        page.wait_for_function(SHEET_GONE)
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()


# A work's model fact on its card: the real card module on the static page, a work of this window's Main.
CARD = """async () => {
    const { paintCardModel } = await import('/static/modules/card_model.js');
    const card = document.createElement('div');
    card.className = 'chat-live-card';
    card.dataset.taskId = 'card-task';
    const meta = document.createElement('div');
    meta.dataset.liveMeta = '';
    card.append(meta);
    document.querySelector('#chat-messages').append(card);
    const main = { model: 'claudexor::codex=gpt-6-astra', use_local: false };
    paintCardModel({ metaEl: meta }, { lead: { ...main, basis: 'main' }, target: 'card-task', main, queued: false, since: '',
        processing: { choice: '', resolved: 'standard' }, tiers: { main: '', default: 'standard' } }, { rerender: () => {} });
    card.scrollIntoView({ block: 'center' });
}"""


def test_a_works_model_sheet_answers_its_tier_and_pin_inside_it(toast_ui, tmp_path):
    writes = ModelWrites()
    page = _model_page(toast_ui, 390, 844, touch=True, writes=writes)
    name = f'toast-card-model-sheet-{toast_ui["engine"]}'
    facts = {}
    sheet = page.locator('.ui-popup.model-sheet')
    answered = []

    def task_model(route):  # CLIENT_CONTRACT §5: one act on a work's model
        answered.append(route.request.post_data)
        route.fulfill(json={'ok': True, 'task_id': 'card-task', 'applied': 'next_step', 'processing': {'choice': 'fast', 'resolved': 'fast'}})

    try:
        page.route('**/api/tasks/*/model', task_model)
        page.evaluate(CARD)
        page.evaluate(KEPT, 'Earlier page notice.')
        page.locator('.card-model-fact').tap()
        sheet.locator('.model-tier-seg[data-tier="fast"]').wait_for()
        sheet.locator('.chat-model-pin').first.wait_for()
        rest(page)
        assert sheet.locator('.card-model-head').count() == 1 and page.evaluate(SHEET)['bottom'] == 'bottom'
        facts['opened'] = opened = page.evaluate(TOASTS)
        assert [(n['where'], n['visible'], n['hit']) for n in opened] == [('page', False, False)], ('held behind the scrim', facts)
        # A tier is the work's own act: its answer stays in the sheet, which stays open.
        sheet.locator('.model-tier-seg[data-tier="fast"]').tap()
        sheet.locator('.toast').wait_for()
        rest(page)
        facts['tier'] = tier = page.evaluate(TOASTS)
        setup_browser.capture(page, f'{name}-tier')
        assert [(n['where'], n['visible'], n['hit'], n['inSheet']) for n in _of(tier, 'sheet')] == [('sheet', True, True, True)], facts
        assert _of(tier, 'sheet')[0]['text'].startswith('Fast for this work.'), facts
        _press_at(page, _of(tier, 'sheet')[0]['box'], True)
        assert _of(page.evaluate(TOASTS), 'sheet') == [] and page.evaluate(SHEET)['sheet'], ('the × hides only the notice', facts)
        # A Pin the server refuses.
        sheet.locator('.chat-model-pin').first.tap()
        sheet.locator('.toast').wait_for()
        rest(page)
        facts['pin'] = pin = page.evaluate(TOASTS)
        assert [(n['text'], n['visible'], n['hit']) for n in _of(pin, 'sheet')] == [('The pins could not be saved.', True, True)], facts
        _press_at(page, _of(pin, 'sheet')[0]['box'], True)
        assert page.evaluate(SHEET)['sheet'], facts
        page.keyboard.press('Escape')
        page.wait_for_function(SHEET_GONE)
        rest(page)
        assert [(n['where'], n['visible'], n['hit']) for n in page.evaluate(TOASTS)] == [('page', True, True)], facts
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()


def test_a_notifications_open_runs_once_however_often_enter_comes_while_it_fades(toast_ui, tmp_path):
    """The notice leaves over 180 ms, and its button is still there to take the next Enter: Open is one act per notice."""
    page = _open(toast_ui, *WIDE)
    name = f'toast-open-once-{toast_ui["engine"]}'
    facts = {}
    try:
        assert page.evaluate(ROUTED, 'once-task') == 'in_app'
        routed = page.locator(f'{STACK} .toast', has_text='Task finished')
        routed.get_by_role('button', name='Open').focus()
        page.keyboard.press('Enter')
        page.wait_for_timeout(70)  # inside the fade
        page.keyboard.press('Enter')
        routed.wait_for(state='detached')
        facts['opened'] = page.evaluate('window.opened')
        assert len(facts['opened']) == 1, ('one notice, one Open', facts)
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()


def test_a_photos_open_in_a_shell_that_cannot_open_files_copies_its_link_inside_the_reader(toast_ui, tmp_path):
    """A launcher older than its file bridge (or one with neither method) degrades to the copy-link handoff, and the reader
    that asked hears it where it is pressed. Without a shell, Open is the browser's own new tab, and says nothing."""
    page = _modal_page(toast_ui, False)
    name = f'toast-open-no-bridge-{toast_ui["engine"]}'
    facts = {}
    dialog = page.locator('dialog.document-reader[open]')
    tile = page.locator('#chat-messages .chat-photo-open')
    try:
        page.evaluate("() => { window.__opened = []; window.open = (...args) => { window.__opened.push(args[0]); return null; }; }")
        page.evaluate("() => { delete window.pywebview; window.clip.link = true; }")
        tile.click()
        dialog.wait_for()
        dialog.locator('[data-reader-action="open"]').click()
        page.wait_for_timeout(300)
        facts['web'] = {'opened': len(page.evaluate('window.__opened')), 'notices': page.evaluate(NOTICES)}
        assert facts['web'] == {'opened': 1, 'notices': 0}, ('the browser opens its own tab, quietly', facts)
        page.keyboard.press('Escape')
        dialog.wait_for(state='detached')
        # The desktop shell with a bridge that has neither file method: its interceptor stands in front of window.open.
        page.evaluate("""() => { window.pywebview = { api: {} }; window.dispatchEvent(new Event('pywebviewready')); }""")
        tile.click()
        dialog.wait_for()
        dialog.locator('[data-reader-action="open"]').click()
        page.locator('.toast').wait_for()
        rest(page)
        facts['shell'] = seen = page.evaluate(MODAL_FACTS)
        setup_browser.capture(page, f'{name}-copied')
        assert (seen['text'], seen['page'], seen['closeHit']) == ('Link copied — open it in your browser.', [], True), facts
        assert page.evaluate("window.__opened.length") == 1, 'no second tab'
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()


STACK_FACTS = """() => {
    const dialog = document.querySelector('dialog[open]');
    const stack = dialog.querySelector(':scope > .toast-stack--room');
    const box = (el) => { const r = el.getBoundingClientRect(); return { top: r.top, bottom: r.bottom, left: r.left, right: r.right }; };
    const hit = (el) => { const r = el.getBoundingClientRect();
        return el.contains(document.elementFromPoint((r.left + r.right) / 2, (r.top + r.bottom) / 2)); };
    const actions = [...dialog.querySelectorAll('[data-reader-action]')].filter((el) => el.getClientRects().length);
    const toasts = [...stack.querySelectorAll('.toast')];
    return { count: toasts.length, stack: box(stack), view: [innerWidth, innerHeight],
        scrolls: stack.scrollHeight > stack.clientHeight + 1, scrollTop: stack.scrollTop,
        actions: actions.map((el) => ({ name: el.dataset.readerAction, hit: hit(el) })),
        closes: toasts.map((toast) => { const close = toast.querySelector('.toast-dismiss'); return { box: box(close),
            shown: box(close).top >= 0 && box(close).bottom <= innerHeight }; }) };
}"""


def test_a_readers_notices_are_bounded_to_it_and_scroll_so_every_close_and_action_stays_reachable(toast_ui, tmp_path):
    page = _modal_page(toast_ui, True, height=640)
    name = f'toast-reader-bounded-{toast_ui["engine"]}'
    facts = {}
    dialog = page.locator('dialog.document-reader[open]')
    try:
        page.evaluate(STRETCH)
        page.locator('#chat-messages .chat-photo-open').tap()
        dialog.wait_for()
        page.evaluate("""() => { window.clip.mode = 'reject';
            window.clip.error = 'The browser refused clipboard access for this page; allow it in the site settings and try again.'; }""")
        for _ in range(8):  # eight refusals inside one notice's six seconds
            dialog.locator('[data-reader-action="copy"]').evaluate('el => el.click()')
            page.wait_for_timeout(40)
        page.wait_for_function(f'() => {NOTICES} === 8')
        rest(page)
        facts['eight'] = seen = page.evaluate(STACK_FACTS)
        setup_browser.capture(page, f'{name}-eight')
        assert seen['count'] == 8 and seen['stack']['top'] >= 0, ('inside the screen', facts)
        assert all(action['hit'] for action in seen['actions']) and seen['actions'], ('the reader\'s actions stay clear', facts)
        assert seen['scrolls'], ('bounded: the column scrolls', facts)
        # Every close is reached by scrolling the column, the oldest first.
        page.locator('dialog[open] > .toast-stack--room').evaluate('el => { el.scrollTop = 0; }')
        page.wait_for_timeout(100)
        top = page.evaluate(STACK_FACTS)
        assert top['closes'][0]['shown'] and top['actions'] == seen['actions'], ('the oldest × is reached', facts)
        page.locator('dialog[open] > .toast-stack--room').evaluate('el => { el.scrollTop = el.scrollHeight; }')
        page.wait_for_timeout(100)
        bottom = page.evaluate(STACK_FACTS)
        assert bottom['closes'][-1]['shown'], ('and the newest', facts)
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()


def test_the_place_sheet_takes_the_notices_it_hosted_with_it(toast_ui, tmp_path):
    page = _open(toast_ui, *WIDE)
    name = f'toast-place-sheet-{toast_ui["engine"]}'
    facts = {}
    try:
        facts = page.evaluate("""async () => {
            const { sheetShell, showSheet } = await import('/static/modules/place_sheet.js');
            const { showToast } = await import('/static/modules/toast.js');
            const dialog = sheetShell('A place', 'meta');
            const sheet = showSheet(dialog, { returnFocus: document.body });
            const toast = showToast('Said inside the place sheet.', 'warn', { host: dialog, ttl: 6000, haptic: false });
            const before = toast.isConnected && toast.closest('dialog') === dialog;
            sheet.close();
            await new Promise((resolve) => setTimeout(resolve, 50));
            return { before, left: toast.parentNode === null };
        }""")
        assert facts == {'before': True, 'left': True}, ('the notice, its timer and its listener leave with the sheet', facts)
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()


# The room's notices (room_notice.js: the history event, the Panic line, "Project list restored") use the page's stack,
# so the page's hold behind a blocking surface and the room's own withdrawal must not fight: a notice the room withdrew
# while held never comes back when the surface closes, and a notice the hold kept is shown again, its time running.
HOLD_AND_SEAM = """async (step) => {
    const { roomNotice } = await import('/static/modules/room_notice.js');
    const facts = () => ({ notices: [...document.querySelectorAll('#toast-stack .toast:not(.is-hiding)')]
        .map((el) => el.querySelector('.toast-words').textContent),
        held: document.querySelector('#toast-stack')?.hasAttribute('data-held') ?? null });
    const dialog = document.createElement('dialog');
    dialog.textContent = 'A blocking surface.';
    document.body.append(dialog);
    const tick = () => new Promise((resolve) => setTimeout(resolve, 60));
    const out = {};
    if (step === 'withdrawn') {
        dialog.showModal();
        const notice = roomNotice('Some saved history could not be loaded.', 'failed');
        await tick();
        out.during = facts();
        notice.dispose();  // the room withdraws it (left or covered) while the page is held
        dialog.close();
    } else {
        roomNotice('Project list restored.', 'restored');
        await tick();
        dialog.showModal();
        await tick();
        out.during = facts();
        dialog.close();
    }
    dialog.remove();
    await tick();
    out.after = facts();
    return out;
}"""


def test_the_pages_hold_and_the_rooms_withdrawal_do_not_fight(toast_ui, tmp_path):
    page = _open(toast_ui, *WIDE)
    name = f'toast-hold-and-seam-{toast_ui["engine"]}'
    facts = {}
    try:
        facts['withdrawn'] = page.evaluate(HOLD_AND_SEAM, 'withdrawn')
        assert facts['withdrawn']['during']['held'] is True, facts
        assert facts['withdrawn']['after']['notices'] == [], ('withdrawn while held: not resurrected', facts)
        facts['kept'] = page.evaluate(HOLD_AND_SEAM, 'kept')
        assert facts['kept']['during'] == {'notices': ['Project list restored.'], 'held': True}, facts
        assert facts['kept']['after'] == {'notices': ['Project list restored.'], 'held': False}, ('kept by the hold', facts)
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()


def _bar_corner(page):
    """The page notices' own corner in Main, read from its bar alone: one step (--space-2) under where the bar ends."""
    return page.evaluate("""() => document.querySelector('#page-chat > .app-page-header').getBoundingClientRect().bottom
        + parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--space-2'))""")


# The search sheet, the composer's field (the column's edges), the page's stack and the separate in-feed gap.
SEARCH_AND_STACK = """() => { const box = (el) => (el && !el.hidden && el.getClientRects().length ? el.getBoundingClientRect().toJSON() : null);
    const stack = document.getElementById('toast-stack');
    const gap = document.querySelector('#chat-messages .chat-load-older > .chat-history-gap:not([hidden])'), g = box(gap);
    return { sheet: box(document.querySelector('#page-chat .chat-find')), field: box(document.querySelector('#chat-input-area .chat-field')),
             stack: box(stack?.firstElementChild ? stack : null), gap: g && {box: g, words: gap.textContent,
                 reached: gap.contains(document.elementFromPoint(g.left + g.width / 2, g.top + g.height / 2))},
             notices: [...document.querySelectorAll('#toast-stack .toast:not(.is-hiding)')].map((t) => t.textContent.trim()) }; }"""


@pytest.mark.parametrize('direction', ['ltr', 'rtl'])
def test_page_notices_stand_below_an_open_search_and_the_rooms_news_waits_under_it(toast_ui, tmp_path, direction):
    """The room's search is its own layer under its bar at the room's trailing end, the same inline end the page's
    notices stand at: while they would cross it they stand below it, and back at their place once it closes (toast.js),
    in either writing direction (owner 27.11, right-to-left variant A). The room's own news (its failed history read)
    leaves while the search covers the room, as under its work list (room_notice.js)."""
    page = seed_page(toast_ui, 900, 700)
    page.route('**/api/chat/history*', lambda route: route.fulfill(status=503, json={'error': 'History unavailable'}))
    page.add_init_script(f'({STRETCH})()')  # the news outlives every wait below: only the search's cover takes it away
    page.goto(toast_ui['url'] + '/')
    page.wait_for_selector('#chat-input', state='attached')
    name = f'toast-below-search-{direction}-{toast_ui["engine"]}'
    facts = {}
    try:
        news = page.locator(f'{STACK} .toast').filter(has_text='Some saved history could not be loaded.')
        news.wait_for()
        for _ in range(2):  # twice: the app may re-apply its language's direction once
            page.evaluate('dir => { document.documentElement.dir = dir; }', direction)
            settle(page)
        page.evaluate("""async () => { const { showToast } = await import('/static/modules/toast.js');
            showToast('A page notice.', 'info', { ttl: 0, haptic: false }); }""")
        rest(page)
        facts['with_news'] = page.evaluate(SEARCH_AND_STACK)
        _search(page)
        news.wait_for(state='detached')
        rest(page)
        facts['without_news'] = page.evaluate(SEARCH_AND_STACK)
        page.keyboard.press('Escape')
        page.wait_for_selector('#page-chat .chat-find', state='hidden')
        rest(page)
        # Compare one notice on both sides. With Search closed, the in-feed failure and gap still reserve room.
        facts['own'] = page.evaluate(SEARCH_AND_STACK)
        facts['corner'] = _bar_corner(page)
        page.locator('#chat-messages').get_by_role('button', name='Retry loading messages').wait_for()
        setup_browser.capture(page, f'{name}-docked-retry')
        _search(page)
        rest(page)
        facts['open'] = page.evaluate(SEARCH_AND_STACK)
        setup_browser.capture(page, name)
        page.keyboard.press('Escape')
        page.wait_for_selector('#page-chat .chat-find', state='hidden')
        page.wait_for_function("(top) => Math.abs(document.getElementById('toast-stack').getBoundingClientRect().top - top) < 1",
                               arg=facts['own']['stack']['top'])
        facts['closed'] = page.evaluate(SEARCH_AND_STACK)
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()
    own, sheet, field = facts['own']['stack'], facts['open']['sheet'], facts['open']['field']
    trailing = (sheet['right'] - field['right']) if direction == 'ltr' else (sheet['left'] - field['left'])
    assert abs(trailing) <= 1, ('the sheet at the trailing end of the column', direction, facts)
    natural = {**own, 'top': facts['corner'], 'bottom': facts['corner'] + own['height']}
    assert _crosses(natural, sheet), ('the unshifted column would cross Search', facts)
    assert 'Some saved history could not be loaded.' in facts['with_news']['notices'], facts
    for shown in (facts['without_news'], facts['open']):
        assert shown['stack']['top'] >= shown['sheet']['bottom'] and shown['notices'] == ['A page notice.'], facts
    for shown in (facts['own'], facts['open'], facts['closed']):
        gap = shown['gap']
        assert gap and gap['words'] == HISTORY_GAP and gap['box']['height'] > 0 and gap['reached'], ('NOTICE_DOCKED_GAP', facts)
        assert not _crosses(shown['stack'], gap['box']), ('NOTICE_DOCKED_GAP', facts)
    assert facts['own']['notices'] == facts['closed']['notices'] == ['A page notice.'], facts
    assert facts['closed']['stack']['top'] == pytest.approx(own['top'], abs=1), facts


# Twenty saved messages that hold "reeds" (GET /api/chat/search, a page as chat_search.py answers it): the sheet's list
# fills to its own bound.
REEDS = {'candidates': [{'history_id': f'reeds-{i}', 'row_address': f'reeds-{i}', 'ts': f'2026-11-01T10:{i:02d}:00+00:00',
                         'role': 'assistant', 'text': f'Reeds by the water, note {i}.'} for i in range(20)],
         'next_cursor': None, 'has_more': False, 'searched': {'beginning': True}}

# The page's stack with its notices (each one's action and close: on the screen the room reads, and taking a press at
# its centre) and the room's open search with its close, as laid out.
PLACED = """() => {
    const box = (el) => (el && el.getClientRects().length ? el.getBoundingClientRect().toJSON() : null);
    const hit = (el) => { const r = box(el); if (!r) return false;
        const at = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2); return Boolean(at) && el.contains(at); };
    const stack = document.getElementById('toast-stack'), sheet = document.querySelector('#page-chat .chat-find:not([hidden])');
    const close = sheet?.querySelector('.chat-find-close');
    return { screen: visualViewport.height, stack: stack.firstElementChild ? box(stack) : null, scroll: stack.scrollTop,
        sheet: box(sheet), close: { box: box(close), hit: hit(close) }, panel: box(document.getElementById('project-panel')),
        notices: [...stack.querySelectorAll('.toast:not(.is-hiding)')].map((toast) => ({ box: box(toast),
            parts: [...toast.querySelectorAll('.toast-action, .toast-dismiss')].map((el) => ({ box: box(el), hit: hit(el) })) })) };
}"""
FRAMES = '() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(() => requestAnimationFrame(r))))'


def _room(toast_ui, width, height, *scripts, search=None, saved=None, touch=None):
    page = seed_page(toast_ui, width, height, touch=touch)
    for script in scripts:
        page.add_init_script(script)
    if search:
        page.route('**/api/chat/search?*', lambda route: route.fulfill(json=search))
    if saved:
        page.route('**/api/chat/history**', lambda route: route.fulfill(json=saved))
    page.goto(toast_ui['url'] + '/')
    page.wait_for_selector('#chat-input', state='attached')
    settle(page)
    _settle_room(page)
    return page


def _notice(page, text, action=False):
    """A kept page notice; `action` (True for Open, or its label) adds its one way on, whose runs `window.__acted` counts."""
    page.evaluate("""async ([text, label]) => { const { showToast } = await import('/static/modules/toast.js');
        showToast(text, 'info', { ttl: 0, haptic: false,
            ...(label ? { action: { label, run() { window.__acted = (window.__acted || 0) + 1; } } } : {}) }); }""",
                  [text, ('Open' if action is True else action) or ''])


def _search(page, words=''):
    page.keyboard.press('ControlOrMeta+f')
    page.wait_for_selector('#page-chat .chat-find:not([hidden])')
    if words:
        page.locator('#page-chat .chat-find-input').fill(words)
        page.wait_for_function("() => document.querySelectorAll('#page-chat .chat-find-results [data-find-index]').length === 20")
    page.evaluate(FRAMES)


def _screen(page, height):
    """A phone's keyboard comes up or goes down: the room reads `height` px of the screen (keyboard_viewport.js)."""
    page.evaluate(f'window.__viewport({height})')
    page.wait_for_function("(h) => getComputedStyle(document.documentElement).getPropertyValue('--vvh').trim() === `${h}px`",
                           arg=height)
    page.evaluate(FRAMES)


def _own_corner(page):
    """Where the page's stack stands of itself: one notice shown and taken away again."""
    _notice(page, 'Where a notice stands of itself.')
    page.evaluate(FRAMES)
    own = page.evaluate(PLACED)
    page.evaluate("() => document.querySelectorAll('#toast-stack .toast').forEach((toast) => toast.dispose())")
    return own


WAITS = "() => document.getElementById('toast-stack').hasAttribute('data-held')"


def _whole_on_screen(facts):
    """Every notice, its action and its close lie on the screen the room reads and take a press; nothing hangs below."""
    for notice in facts['notices']:
        assert notice['box']['top'] >= -0.5 and notice['box']['bottom'] <= facts['screen'] + 0.5, ('the notice on screen', facts)
        for part in notice['parts']:
            assert part['hit'] and part['box']['bottom'] <= facts['screen'] + 0.5, ('its action and close reached', facts)
    assert facts['stack']['bottom'] <= facts['screen'] + 0.5, ('the column ends on the screen', facts)


# A grouped notice as host_modules.js words one (the module names are the fixture's), a one-line one with its way on,
# and a plain one of two lines, short enough for the column below the sheet.
LONG_NEWS = ('Reading notes, Document index, Meeting summaries, Calendar updates, Workspace search and Project reminders did '
             'not start: the page stopped while they were starting last time.')
NEWS = {'short': ('The document is ready.', 'Open'), 'long': (LONG_NEWS, 'Start it'),
        'plain': ('History could not be saved while offline.', None)}
# Whether the notice fits whole between the open search and the room's composer at 375x667 with the keyboard down: the
# grouped one is taller than that room.
FITS_DOWN = {'short': True, 'long': False, 'plain': True}
COMPOSER_TOP = "() => document.querySelector('#page-chat #chat-input-area').getBoundingClientRect().top"
# Every control of the open search whose centre is seen (inside the sheet, on the screen the room reads), and whether a
# press there reaches it.
SEARCH_REACH = """() => { const sheet = document.querySelector('#page-chat .chat-find:not([hidden])').getBoundingClientRect();
    return [...document.querySelectorAll('#page-chat .chat-find:not([hidden]) :is(input, button, [data-find-index])')]
    .map((el) => { const r = el.getBoundingClientRect(), x = r.left + r.width / 2, y = r.top + r.height / 2;
        const at = document.elementFromPoint(x, y);
        return { name: el.className, x, y, reached: Boolean(at) && el.contains(at), at: at?.closest('.toast, button')?.className || null }; })
    .filter((control) => control.y > Math.max(0, sheet.top) && control.y < Math.min(sheet.bottom, visualViewport.height)); }"""
# The third match seen in the sheet, its press counted where it lands (its landing is not under test).
PICK = """() => { const sheet = document.querySelector('#page-chat .chat-find:not([hidden])').getBoundingClientRect();
    const on = [...document.querySelectorAll('#page-chat .chat-find-results [data-find-index]')].filter((option) => {
        const r = option.getBoundingClientRect(), y = r.top + r.height / 2;
        return y > sheet.top && y < Math.min(sheet.bottom, visualViewport.height); });
    const option = on[Math.min(2, on.length - 1)];
    window.__picked = 0;
    option.addEventListener('click', (event) => { window.__picked += 1; event.stopPropagation(); }, { once: true });
    const r = option.getBoundingClientRect();
    return { x: r.left + r.width / 2, y: r.top + r.height / 2, index: option.dataset.findIndex }; }"""


@pytest.mark.parametrize('length', ['short', 'long', 'plain'])
def test_a_notice_waits_while_an_open_sheet_owns_a_short_screen(toast_ui, tmp_path, length):
    """A page notice never stands on an open room sheet (owner 30.11.2026: a sheet may cover what lies under it while it
    owns the interaction; a notice leaves other available controls reachable). With a phone's keyboard up a search full
    of matches ends right above the typing composer (style.css), so no notice has a whole place between them: it waits,
    held as under a modal, the field and Send take their press, and every search control and match seen takes its own,
    a finger's too; a plain two-line notice that the column below the sheet would hold waits as well rather than stand
    on the composer. Once the keyboard goes down it stands whole below the sheet and above the composer where it fits
    there (the grouped one, taller than that room, keeps waiting), and at its own corner once the search closes
    (toast.js)."""
    page = _room(toast_ui, 375, 667, VIEWPORT, search=REEDS)
    text, label = NEWS[length]
    name = f'toast-waits-{length}-{toast_ui["engine"]}'
    facts = {}
    try:
        facts['own'] = _own_corner(page)
        _search(page, 'reeds')
        _screen(page, 295)  # the keyboard up
        _notice(page, text, action=label)
        page.evaluate(FRAMES)
        facts['held'] = {**page.evaluate(PLACED), 'reach': page.evaluate(SEARCH_REACH), 'waits': page.evaluate(WAITS),
                         'composer': page.evaluate(COMPOSER_REACH)}
        setup_browser.capture(page, f'{name}-held')
        _screen(page, 667)
        facts['room'] = {**page.evaluate(PLACED), 'waits': page.evaluate(WAITS), 'composer': page.evaluate(COMPOSER_REACH),
                         'composer_top': page.evaluate(COMPOSER_TOP)}
        _screen(page, 295)
        facts['held_again'] = {**page.evaluate(PLACED), 'waits': page.evaluate(WAITS)}
        facts['pick'] = page.evaluate(PICK)
        page.touchscreen.tap(facts['pick']['x'], facts['pick']['y'])
        page.evaluate(FRAMES)
        facts['tapped'] = page.evaluate("() => ({ picked: window.__picked || 0, acted: window.__acted || 0 })")
        close = next(c for c in page.evaluate(SEARCH_REACH) if 'chat-find-close' in c['name'])
        page.touchscreen.tap(close['x'], close['y'])
        page.wait_for_selector('#page-chat .chat-find', state='hidden')
        page.evaluate(FRAMES)
        facts['closed'] = {**page.evaluate(PLACED), 'waits': page.evaluate(WAITS)}
        _screen(page, 667)  # the field gone, its keyboard goes down
        facts['closed_down'] = {**page.evaluate(PLACED), 'waits': page.evaluate(WAITS)}
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()
    held, room = facts['held'], facts['room']
    own = facts['own']['stack']
    assert held['sheet']['top'] < own['bottom'] and held['sheet']['bottom'] > own['top'], ('the case: over its own place', facts)
    assert all(held['sheet']['bottom'] <= part['y'] < held['screen'] for part in held['composer']), (
        'the case: the search ends above the typing composer', facts)
    assert held['waits'], ('no whole place below the sheet: the notice waits', facts)
    assert all(part['reached'] for part in held['composer']), ('the field and Send take their press', facts)
    assert held['reach'] and all(control['reached'] for control in held['reach']), ('every search control answers', facts)
    assert all(part['reached'] for part in room['composer']), ('the keyboard down: the field and Send take their press', facts)
    if FITS_DOWN[length]:
        assert not room['waits'] and room['stack']['top'] >= room['sheet']['bottom'], ('with room, whole below the sheet', facts)
        assert room['notices'][0]['box']['bottom'] <= room['composer_top'] + 0.5, ('and above the composer', facts)
        _whole_on_screen(room)
    else:
        assert room['waits'], ('no whole place between the sheet and the composer: it keeps waiting', facts)
    assert facts['held_again']['waits'], ('the keyboard up again: it waits again', facts)
    assert facts['tapped'] == {'picked': 1, 'acted': 0}, ('a finger on a match reaches the match, never the notice', facts)
    assert not facts['closed']['waits'], ('the search closed: the notice shows', facts)
    assert facts['closed']['stack']['top'] == pytest.approx(facts['own']['stack']['top'], abs=0.5), ('at its corner', facts)
    _whole_on_screen(facts['closed_down'])


# The column scrolled so that its last notice ends at the column's end: where a reader finds it.
TO_LAST = """() => { const stack = document.getElementById('toast-stack'), last = stack.querySelector('.toast:last-child');
    const remaining = last.getBoundingClientRect().bottom - stack.getBoundingClientRect().bottom;
    // Round toward showing the whole notice, without scrolling to the end of the shadow padding.
    stack.scrollTop = Math.ceil(stack.scrollTop + remaining); }"""


def test_a_column_below_an_open_search_ends_at_its_composer(toast_ui, tmp_path):
    """Page notices below an open search on a phone with its keyboard down stand in one column that ends at the room's
    composer (owner 30.11.2026: a notice leaves other available controls reachable): the first stands whole below the
    sheet, the later ones scroll in the column, a region once cut, the last of them reached whole there with its Open
    and close, and the field and Send take their presses throughout (toast.js placeStack, style.css --toast-lift)."""
    page = _room(toast_ui, 375, 667, VIEWPORT, search=REEDS, saved=history([]))
    name = f'toast-column-ends-at-composer-{toast_ui["engine"]}'
    facts = {}
    try:
        _search(page, 'reeds')
        for i in range(5):
            _notice(page, f'{NEWS["plain"][0]} ({i + 1} of 5)', action=True)
        page.evaluate(FRAMES)
        facts['shown'] = {**page.evaluate(PLACED), 'waits': page.evaluate(WAITS), 'column': page.evaluate(COLUMN),
                          'composer': page.evaluate(COMPOSER_REACH), 'composer_top': page.evaluate(COMPOSER_TOP)}
        setup_browser.capture(page, name)
        page.evaluate(TO_LAST)
        page.evaluate(FRAMES)
        facts['last'] = {**page.evaluate(PLACED), 'composer': page.evaluate(COMPOSER_REACH),
                         'composer_top': page.evaluate(COMPOSER_TOP)}
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()
    shown, last = facts['shown'], facts['last']
    assert not shown['waits'] and shown['stack']['top'] >= shown['sheet']['bottom'], ('the case: below the search', facts)
    assert shown['notices'][0]['box']['bottom'] <= shown['composer_top'] + 0.5, ('the first notice whole above it', facts)
    assert shown['stack']['bottom'] <= shown['composer_top'] + 0.5, ('the column ends at the composer', facts)
    assert shown['column']['region'] == 'region', ('the notices that do not fit scroll in the column', facts)
    assert all(part['reached'] for part in shown['composer']), ('the field and Send take their presses', facts)
    end = last['notices'][-1]
    assert last['stack']['top'] - 0.5 <= end['box']['top'] and end['box']['bottom'] <= last['composer_top'] + 0.5, (
        'the last notice is read whole in the column', facts)
    assert all(part['hit'] for part in end['parts']), ('its Open and close take their presses', facts)
    assert all(part['reached'] for part in last['composer']), ('and the field and Send still do', facts)


DRAFT = '\n'.join(f'Line {i + 1} of a draft that grows' for i in range(6))


def test_a_notice_below_an_open_search_waits_while_a_draft_raises_the_composer(toast_ui, tmp_path):
    """With a phone's keyboard down a notice stands below an open search, above the composer. A draft of several lines
    raises the composer into its place, and the notice waits there, held as under a modal, the field and Send taking
    their presses; as the draft shrinks back it shows again, whole above the composer, though no box but the
    composer's changed (toast.js watches the composer of a room whose sheet the stack stands below). Reduced motion:
    no motion's end places the stack by chance."""
    page = _room(toast_ui, 375, 667, VIEWPORT, search=REEDS, saved=history([]))
    page.emulate_media(reduced_motion='reduce')
    name = f'toast-draft-raises-composer-{toast_ui["engine"]}'
    facts = {}
    try:
        _search(page, 'reeds')
        field = page.locator('#chat-input')
        field.focus()
        settle(page)
        _notice(page, NEWS['plain'][0], action=True)
        page.evaluate(FRAMES)
        facts['shown'] = {**page.evaluate(PLACED), 'waits': page.evaluate(WAITS), 'composer_top': page.evaluate(COMPOSER_TOP)}
        field.fill(DRAFT)
        page.evaluate(FRAMES)
        facts['grown'] = {**page.evaluate(PLACED), 'waits': page.evaluate(WAITS), 'composer': page.evaluate(COMPOSER_REACH),
                          'composer_top': page.evaluate(COMPOSER_TOP)}
        setup_browser.capture(page, f'{name}-grown')
        field.fill('x')
        page.evaluate(FRAMES)
        facts['shrunk'] = {**page.evaluate(PLACED), 'waits': page.evaluate(WAITS), 'composer': page.evaluate(COMPOSER_REACH),
                           'composer_top': page.evaluate(COMPOSER_TOP)}
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()
    shown, grown, shrunk = facts['shown'], facts['grown'], facts['shrunk']
    assert not shown['waits'] and shown['notices'][0]['box']['bottom'] <= shown['composer_top'] + 0.5, (
        'the case: whole between the search and the composer', facts)
    assert grown['composer_top'] < shown['notices'][0]['box']['bottom'], ('the case: the draft raises the composer into it', facts)
    assert grown['sheet']['bottom'] == pytest.approx(shown['sheet']['bottom'], abs=0.5), ('the case: the search stays', facts)
    assert grown['waits'], ('no whole place left above the composer: the notice waits', facts)
    assert all(part['reached'] for part in grown['composer']), ('the field and Send take their presses', facts)
    assert not shrunk['waits'], ('the draft shrinks back: the notice shows again', facts)
    assert shrunk['notices'][0]['box']['bottom'] <= shrunk['composer_top'] + 0.5, ('whole above the composer', facts)
    assert all(part['hit'] for part in shrunk['notices'][0]['parts']), ('its Open and close take their presses', facts)
    assert all(part['reached'] for part in shrunk['composer']), ('the field and Send still do', facts)


# Where ↓ rises above a phone's composer (Retry once a read of the latest failed): its box, its words, whether it is
# shown and what a press at its centre reaches.
DOWN = """() => { const el = document.querySelector('#page-chat .chat-scroll-bottom-btn'), r = el.getBoundingClientRect();
    const at = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
    return { box: r.toJSON(), shown: el.classList.contains('visible'), label: el.getAttribute('aria-label'),
        reached: Boolean(at) && el.contains(at) }; }"""
EDGE_RETRY = """el => {
    const hit = (n, r) => n.contains(document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2));
    const note = el.parentElement.querySelector('.chat-load-older-note');
    const gap = el.parentElement.querySelector('.chat-history-gap:not([hidden])');
    const r = el.getBoundingClientRect(), n = note.getBoundingClientRect();
    const g = gap?.getBoundingClientRect();
    return { box: r.toJSON(), end: Math.max(r.bottom, n.bottom, g?.bottom || 0),
        gap: g?.toJSON(), reached: hit(el, r) && n.height > 0 && hit(note, n) && (!g || hit(gap, g)) }; }"""


def _crosses(a, b):
    return a['left'] < b['right'] and b['left'] < a['right'] and a['top'] < b['bottom'] and b['top'] < a['bottom']


def test_a_column_below_an_open_search_leaves_retry_above_the_composer_its_press(toast_ui, tmp_path):
    """On a phone ↓ stands on the composer's capsule row and rises above the composer's top, and once a read of the
    latest messages failed it is Retry. The same failure has an in-feed Retry below the open Search. A short notice
    clears both Search and the in-feed Retry; a longer column ends above ↓. Each button takes a real tap and retries
    the read without dismissing a notice."""
    reads = []

    def offline(route):
        reads.append(route.request.url)
        route.fulfill(status=503, json={'error': 'offline'})

    # A true coverage warning is below the Retry explanation. Keep enough height for the first short notice there.
    page = seed_page(toast_ui, 375, 707, touch=True)
    page.route('**/api/chat/history?*', offline)
    page.route('**/api/chat/search?*', lambda route: route.fulfill(json=REEDS))
    name = f'toast-column-leaves-retry-{toast_ui["engine"]}'
    facts = {}
    try:
        page.goto(toast_ui['url'] + '/')
        settle(page)
        _settle_room(page)
        facts['corner_top'], facts['gap'] = page.locator(STACK).evaluate("""el => [el.getBoundingClientRect().top,
            parseFloat(getComputedStyle(el).getPropertyValue('--space-2'))]""")
        _search(page, 'reeds')
        retry = page.locator('#chat-messages').get_by_role('button', name='Retry loading messages')
        retry.wait_for()
        page.wait_for_selector('#page-chat .chat-scroll-bottom-btn.visible')

        _notice(page, NEWS['short'][0])
        rest(page)
        facts['short'] = short = {**page.evaluate(PLACED), 'edge': retry.evaluate(EDGE_RETRY), 'waits': page.evaluate(WAITS)}
        setup_browser.capture(page, f'{name}-plain-phone-short')
        notice, sheet, edge = short['notices'][0]['box'], short['sheet'], short['edge']['box']
        # Use the same short notice's dimensions at the empty stack's corner and just past Search.
        top = facts['corner_top']
        natural = {**notice, 'top': top, 'bottom': top + notice['height']}
        sheet_top = ceil(sheet['bottom']) + facts['gap']
        after_sheet = {**notice, 'top': sheet_top, 'bottom': sheet_top + notice['height']}
        assert _crosses(natural, sheet) and not _crosses(natural, edge), ('the short notice only crosses Search at first', facts)
        assert _crosses(after_sheet, edge), ('clearing Search alone would cover the in-feed Retry', facts)
        assert short['edge']['gap'] and short['edge']['gap']['height'] > 0, ('the failure has a separate visible gap', facts)
        assert not short['waits'] and notice['top'] >= short['edge']['end'] and short['edge']['reached'], facts
        before = len(reads)
        with page.expect_request('**/api/chat/history?*'):
            page.touchscreen.tap(edge['x'] + edge['width'] / 2, edge['y'] + edge['height'] / 2)
        retry.wait_for()  # the stub fails again, leaving both inputs to Retry available
        assert len(reads) == before + 1 and page.locator('#toast-stack .toast').filter(has_text=NEWS['short'][0]).is_visible(), facts
        page.locator('#toast-stack .toast').evaluate('toast => toast.dispose()')

        # The first notice must fit between Retry's explanation and ↓; the other two still carry an action.
        _notice(page, 'The document is ready.')
        for i in (2, 3):
            _notice(page, f'{NEWS["plain"][0]} ({i} of 3)', action=True)
        page.evaluate(FRAMES)
        facts['shown'] = {**page.evaluate(PLACED), 'waits': page.evaluate(WAITS), 'down': page.evaluate(DOWN),
                          'edge': retry.evaluate(EDGE_RETRY), 'composer_top': page.evaluate(COMPOSER_TOP), 'reads': len(reads)}
        setup_browser.capture(page, name)
        down = facts['shown']['down']['box']
        with page.expect_request('**/api/chat/history?*'):
            page.touchscreen.tap(down['x'] + down['width'] / 2, down['y'] + down['height'] / 2)
        page.evaluate(FRAMES)
        facts['tapped'] = {'reads': len(reads), 'notices': len(page.evaluate(PLACED)['notices'])}
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()
    shown, down = facts['shown'], facts['shown']['down']
    assert down['shown'] and 'Retry' in (down['label'] or ''), ('the case: Retry shown above the composer', facts)
    assert down['box']['top'] < shown['composer_top'] - 0.5, ('the case: it rises above the composer', facts)
    assert not shown['waits'] and shown['stack']['top'] >= shown['sheet']['bottom'], ('the case: below the search', facts)
    assert shown['stack']['top'] >= shown['edge']['end'] and shown['edge']['reached'], ('the in-feed Retry and note', facts)
    assert shown['stack']['bottom'] <= down['box']['top'] + 0.5, ('the column ends above Retry', facts)
    assert shown['notices'][0]['box']['bottom'] <= shown['stack']['bottom'] + 0.5, ('the first notice is whole', facts)
    assert shown['notices'][-1]['box']['bottom'] > down['box']['top'], ('the case: the later notices need the scroll', facts)
    assert down['reached'], ('a press on Retry reaches Retry', facts)
    assert facts['tapped'] == {'reads': shown['reads'] + 1, 'notices': 3}, ('Retry reads again; no notice closes', facts)


HISTORY_GAP = 'Some saved history is not loaded. Shown messages may have gaps.'
HISTORY_EDGE = """() => {
    const feed = document.getElementById('chat-messages'), edge = feed.querySelector('.chat-load-older');
    const button = edge.querySelector('button'), note = edge.querySelector('.chat-load-older-note');
    const r = note.getBoundingClientRect(), x = r.left + r.width / 2, y = r.top + r.height / 2;
    const target = document.elementFromPoint(x, y);
    return { scroll: feed.scrollTop, range: feed.scrollHeight - feed.clientHeight, note: r.toJSON(),
        feedTop: feed.getBoundingClientRect().top,
        button: button.hidden ? null : button.getBoundingClientRect().toJSON(), reached: note.contains(target),
        bySearch: Boolean(target?.closest('.chat-find')) };
}"""


@pytest.mark.parametrize('missing', [True, False], ids=['gap', 'beginning'])
def test_a_sparse_history_note_reserves_only_a_real_gap(toast_ui, tmp_path, missing):
    saved = history(['One saved message in a short conversation.'])
    if missing:
        saved['coverage']['spans']['chat']['gaps'] = ['archive_unreadable']
    page = _room(toast_ui, 375, 667, saved=saved)
    note = page.locator('#chat-messages .chat-load-older-note')
    note.wait_for()
    assert note.inner_text() == (HISTORY_GAP if missing else 'Beginning of saved history')
    corner = _bar_corner(page)  # no stack yet; the beginning control measures this corner after show
    _notice(page, NEWS['short'][0])
    rest(page)
    layout = {**page.evaluate(PLACED), 'edge': page.evaluate(HISTORY_EDGE), 'corner': corner}
    name = f'toast-sparse-history-{toast_ui["engine"]}-{"gap" if missing else "beginning"}'
    setup_browser.capture(page, name)
    save_evidence(tmp_path, name, layout)
    edge = layout['edge']
    assert edge['button'] is None and edge['scroll'] == 0 and edge['range'] <= 1, layout
    shown = layout['notices'][0]['box']
    if missing:
        natural = {**shown, 'top': corner, 'bottom': corner + shown['height']}
        assert _crosses(natural, edge['note']), ('NOTICE_SPARSE_GAP_CONTROL', layout)
        assert shown['top'] >= edge['note']['bottom'] - 0.5 and edge['reached'], ('NOTICE_SPARSE_GAP', layout)
    else:
        assert shown['top'] == pytest.approx(corner, abs=1), ('NOTICE_BEGINNING_DOES_NOT_RESERVE', layout)
    _whole_on_screen(layout)
    page.close()


@pytest.mark.parametrize('reduce', [False, True], ids=['motion', 'reduced'])
def test_dismissing_the_widest_notice_gives_back_the_corner_in_one_move(toast_ui, tmp_path, reduce):
    saved = history([])
    saved['coverage']['spans']['chat']['gaps'] = ['archive_unreadable']
    page = _room(toast_ui, *WIDE, saved=saved, touch=False)
    page.emulate_media(reduced_motion='reduce' if reduce else 'no-preference')
    name = f'toast-glide-from-history-gap-{toast_ui["engine"]}-{"reduced" if reduce else "motion"}'
    facts = {}
    try:
        note = page.locator('#chat-messages .chat-load-older-note')
        note.wait_for()
        assert note.inner_text() == HISTORY_GAP
        wide = 'The saved conversation is ready to read.'
        _notice(page, ' '.join([wide] * 8))
        _notice(page, 'Done')
        rest(page)
        facts['corner'] = _bar_corner(page)
        facts['edge'] = page.evaluate(HISTORY_EDGE)
        facts['before'] = _read(page)
        facts['during'] = page.locator(STACK).evaluate("""async stack => {
            const [first, second] = stack.querySelectorAll('.toast');
            const top = () => second.getBoundingClientRect().top;
            first.querySelector('.toast-dismiss').click();
            const tops = [top()];
            const starts = second.getAnimations().filter(a => a.transitionProperty === 'transform')
                .map(a => new DOMMatrixReadOnly(a.effect.getKeyframes()[0].transform).m42);
            for (let i = 0; i < 4; i += 1) {
                await new Promise(requestAnimationFrame);
                tops.push(top());
            }
            return {tops, starts};
        }""")
        page.locator(STACK).get_by_text(wide, exact=False).wait_for(state='detached')
        rest(page)
        facts['after'] = _read(page)
        assert note.inner_text() == HISTORY_GAP
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()
    edge, before, after, corner = facts['edge'], facts['before'], facts['after'], facts['corner']
    natural = {**before, 'top': corner, 'bottom': corner + before['height']}
    assert edge['reached'] and _crosses(natural, edge['note']), ('the wide column needs the gap', facts)
    assert before['top'] >= edge['note']['bottom'] - 0.5 and before['top'] > corner + 1, facts
    assert len(after['toasts']) == 1 and after['left'] >= edge['note']['right'], ('the narrower column clears it', facts)
    final = after['toasts'][0]['top']
    assert final == pytest.approx(corner, abs=1), facts
    tops, starts = facts['during']['tops'], facts['during']['starts']
    if reduce:
        assert not starts and tops == pytest.approx([final] * len(tops), abs=0.5), ('NOTICE_GAP_DISMISS_AT_ONCE', facts)
    else:
        travel = before['toasts'][1]['top'] - final
        assert starts == pytest.approx([travel], abs=0.5), ('NOTICE_GAP_DISMISS_GLIDE', facts)


@pytest.mark.parametrize('direction', ['ltr', 'rtl'])
def test_a_scrolled_history_gap_does_not_claim_the_column_below_search(toast_ui, tmp_path, direction):
    saved = history([f'Saved message {n} in the scrollable conversation.' for n in range(20)])
    saved['coverage']['spans']['chat']['gaps'] = ['archive_unreadable']
    saved.update(has_more=True, next_cursor='before:search')
    page = _room(toast_ui, 375, 667, saved=saved, search=REEDS)
    page.evaluate('dir => { document.documentElement.dir = dir; }', direction)
    feed = page.locator('#chat-messages')
    note = feed.locator('.chat-load-older-note')
    note.wait_for(state='attached')
    assert note.inner_text() == HISTORY_GAP
    feed.evaluate('el => { el.scrollTop = 0; }')
    rest(page)
    _notice(page, 'The November conversation is ready to read.', action=True)
    rest(page)
    name = f'toast-search-history-scroll-{direction}-{toast_ui["engine"]}'
    corner = _bar_corner(page)  # before either Search or the in-feed gap lowers it
    measured = {'corner': corner}
    _search(page, 'reeds')

    def measure(label, pos):
        feed.evaluate('(el, pos) => { el.scrollTop = pos; }', pos)
        rest(page)
        measured[label] = {**page.evaluate(PLACED), 'edge': page.evaluate(HISTORY_EDGE), 'held': page.evaluate(WAITS)}
        setup_browser.capture(page, f'{name}-{label}')

    measure('open', 0)
    initial = measured['open']
    edge, sheet = initial['edge'], initial['sheet']
    # Both rows must slip behind Search, while the button is still exposed by the old floor.
    hide_at = max(edge['button']['bottom'], edge['note']['bottom']) - sheet['bottom']
    old_exit_at = edge['button']['bottom'] - max(corner, edge['feedTop'])
    away_at = ceil((max(0, hide_at) + min(old_exit_at, edge['range'])) / 2)
    assert edge['scroll'] == 0 and max(0, hide_at) < away_at < min(old_exit_at, edge['range']), (
        'NOTICE_SEARCH_SCROLL_CONTROL', measured, hide_at, old_exit_at, away_at)
    measure('away', away_at)
    # Cross the sheet's edge gradually; the final step need not wake the observer.
    feed.evaluate('''async el => {
        for (let y = el.scrollTop - 5; y > 0; y -= 5) { el.scrollTop = y; await new Promise(requestAnimationFrame); }
    }''')
    measure('returned', 0)
    save_evidence(tmp_path, name, measured)
    away, back = measured['away'], measured['returned']
    edge, sheet = away['edge'], away['sheet']
    scroll, button = edge['scroll'], edge['button']
    assert scroll == pytest.approx(away_at, abs=1), ('NOTICE_SEARCH_SCROLL_CONTROL', measured)
    assert max(corner, edge['feedTop']) < button['bottom'] < sheet['bottom'] and edge['note']['bottom'] < sheet['bottom'], (
        'NOTICE_SEARCH_SCROLL_CONTROL', measured)
    gap = page.locator(STACK).evaluate("el => parseFloat(getComputedStyle(el).getPropertyValue('--space-2'))")
    sheet_top = ceil(sheet['bottom']) + gap
    drawn = away['notices'][0]['box']
    just_below_search = {**away['stack'], 'top': sheet_top, 'bottom': sheet_top + drawn['height']}
    projected = {**button, 'top': button['top'] + scroll, 'bottom': button['bottom'] + scroll}
    assert _crosses(just_below_search, projected), ('NOTICE_SEARCH_SCROLL_PROJECTION', measured)
    # First test the obsolete column offset; the old guard still reserves the projected button under Search.
    assert away['stack']['top'] == pytest.approx(sheet_top, abs=1), ('NOTICE_SEARCH_SCROLL', measured)
    assert not away['held'] and edge['bySearch'], away
    _whole_on_screen(away)
    for layout in (initial, away, back):
        assert len(layout['notices']) == 1, layout
        assert layout['close']['hit'] and layout['stack']['top'] >= layout['sheet']['bottom'] - 0.5, layout
    # Only after the history edge slips behind Search is there room for the whole notice above ↓.
    for layout in (initial, back):
        assert layout['held'] and layout['edge']['reached'], ('NOTICE_SEARCH_EDGE_VISIBLE', layout)
        assert layout['stack']['height'] < layout['notices'][0]['box']['height'], layout
    assert back['edge']['scroll'] == 0 and back['edge']['note']['height'] > 0, back
    assert back['edge']['reached'] and back['stack']['top'] == pytest.approx(initial['stack']['top'], abs=1), measured
    assert back['stack']['top'] > away['stack']['top'] + 1, ('NOTICE_SEARCH_RETURN_RESERVES_EDGE', measured)
    assert not _crosses(back['edge']['note'], back['notices'][0]['box']), ('NOTICE_SEARCH_RETURN_GAP', measured)
    page.close()


# The column, where it must end (the composer, or ↓'s place above it) and what a press just inside that end reaches at
# the column's middle.
TIGHT = """() => { const stack = document.getElementById('toast-stack'), s = stack.getBoundingClientRect();
    const area = document.querySelector('#page-chat #chat-input-area').getBoundingClientRect();
    const down = document.querySelector('#page-chat .chat-scroll-bottom-btn').getBoundingClientRect();
    const end = Math.min(area.top, down.top), at = document.elementFromPoint(s.left + s.width / 2, end + 1);
    const first = stack.querySelector('.toast:not(.is-hiding)');
    return { top: s.top, bottom: s.bottom, end, first: first ? first.offsetHeight : 0, waits: stack.hasAttribute('data-held'),
        region: stack.getAttribute('role'), clear: !at || !stack.contains(at) }; }"""


def test_a_column_tighter_than_its_shadow_room_ends_where_the_composer_begins(toast_ui, tmp_path):
    """A short phone screen leaves the column below an open search less room above the composer (and ↓'s place) than a
    notice's shadow room, 62 px, though its first notice fits: the column's box still ends there (style.css: its shadow
    padding is never more than its room), so a press just inside the composer's place never meets the column; the
    later notices scroll in it and the last is read whole."""
    page = _room(toast_ui, 375, 520, search=REEDS, touch=True)
    name = f'toast-tight-column-below-search-{toast_ui["engine"]}'
    facts = {'heights': []}
    try:
        _search(page, 'reeds')
        for text in ('Saved.', 'Copied.', 'Done.'):
            _notice(page, text)
        page.evaluate(FRAMES)
        tight, height = page.evaluate(TIGHT), 520
        for _ in range(4):  # the screen that leaves the column between its first notice and its shadow room
            room = tight['end'] - tight['top']
            if not tight['waits'] and tight['first'] <= room < 62:
                break
            height += round((tight['first'] + 62) / 2 - room)
            page.set_viewport_size({'width': 375, 'height': height})
            page.wait_for_function('(h) => Math.round(visualViewport.height) === h', arg=height)
            page.evaluate(FRAMES)
            tight = page.evaluate(TIGHT)
            facts['heights'].append([height, tight])
        facts['tight'] = tight
        setup_browser.capture(page, name)
        page.evaluate(TO_LAST)
        page.evaluate(FRAMES)
        facts['last'] = page.evaluate(PLACED)
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()
    tight, last = facts['tight'], facts['last']['notices'][-1]
    assert not tight['waits'] and tight['first'] <= tight['end'] - tight['top'] < 62, ('the case: tighter than 62 px', facts)
    assert tight['region'] == 'region', ('the case: the later notices scroll in the column', facts)
    assert tight['bottom'] <= tight['end'] + 0.5, ('the column ends where the composer begins', facts)
    assert tight['clear'], ('a press just inside the composer never meets the column', facts)
    assert tight['top'] - 0.5 <= last['box']['top'] and last['box']['bottom'] <= tight['end'] + 0.5, ('the last read whole', facts)
    assert all(part['hit'] for part in last['parts']), ('its close takes its press', facts)


# The first kept notice's words: the column's edge they wear (the shared fade), and whether the column is a scroll
# region and a Tab stop, with its window and the notice's height.
WORN = """() => { const stack = document.getElementById('toast-stack');
    const words = stack.querySelector('.toast:not(.is-hiding) .toast-words');
    return { waits: stack.hasAttribute('data-held'), above: words.hasAttribute('data-scroll-above'),
        below: words.hasAttribute('data-scroll-below'), view: words.style.getPropertyValue('--toast-view-height'),
        region: stack.getAttribute('role'), tab: stack.hasAttribute('tabindex'), room: stack.clientHeight,
        first: words.closest('.toast').offsetHeight }; }"""


def test_a_notice_let_go_below_an_open_search_reads_whole(toast_ui, tmp_path):
    """A short phone screen leaves an open search no whole place below it for a notice: the notice waits. The window
    grows and it fits, in a column tighter than its shadow room: it shows whole, its words wearing no edge of the column
    it waited in, and a lone notice that fits is no scroll region or Tab stop (toast.js measures the cut where it places
    the column)."""
    page = _room(toast_ui, 375, 466, search=REEDS, saved=history([]), touch=True)
    name = f'toast-let-go-below-search-{toast_ui["engine"]}'
    facts = {}
    try:
        _search(page, 'reeds')
        _notice(page, 'Saved.')
        page.evaluate(FRAMES)
        facts['held'] = page.evaluate(WORN)
        page.set_viewport_size({'width': 375, 'height': 520})
        page.wait_for_function('(h) => Math.round(visualViewport.height) === h', arg=520)
        page.evaluate(FRAMES)
        facts['shown'] = page.evaluate(WORN)
        setup_browser.capture(page, name)
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()
    held, shown = facts['held'], facts['shown']
    assert held['waits'], ('the case: on the short screen it waits', facts)
    assert not shown['waits'] and shown['first'] <= shown['room'] < 62, ('the case: let go in a tight column', facts)
    assert not (shown['above'] or shown['below'] or shown['view']), ('its words wear no edge', facts)
    assert not shown['region'] and not shown['tab'], ('a lone notice that fits is no scroll region', facts)


# A search with older matches still to read ends in its "Search older messages" footer.
REEDS_PAGED = {**REEDS, 'has_more': True, 'next_cursor': 'next-page',
               'searched': {'reached_ts': '2026-11-01T09:59:00+00:00', 'beginning': False}}
# Nine points over that footer: which take a press for it, which land on a notice.
FOOTER = """() => { const more = document.querySelector('#page-chat .chat-find-more'), r = more.getBoundingClientRect(), points = [];
    for (const fx of [0.1, 0.5, 0.9]) for (const fy of [0.1, 0.5, 0.9]) {
        const at = document.elementFromPoint(r.left + r.width * fx, r.top + r.height * fy);
        points.push({ more: more.contains(at), notice: Boolean(at?.closest('.toast')) }); }
    return { box: r.toJSON(), points }; }"""


def test_a_paged_search_keeps_its_footer_while_a_notice_waits(toast_ui, tmp_path):
    """On a phone held sideways a search with older matches still to read ends in its "Search older messages" footer:
    a page notice with no whole place below the sheet waits, so no point of the footer lies under it; once the search
    closes the notice stands whole at its corner (toast.js)."""
    page = _room(toast_ui, 844, 390, search=REEDS_PAGED, touch=True)  # a phone held sideways
    name = f'toast-paged-footer-{toast_ui["engine"]}'
    facts = {}
    try:
        _search(page, 'reeds')
        page.wait_for_selector('#page-chat .chat-find-more')
        facts['before'] = page.evaluate(FOOTER)
        _notice(page, 'History could not be saved while offline. Your draft stays in this tab.', action=True)
        page.evaluate(FRAMES)
        facts['held'] = {**page.evaluate(PLACED), 'footer': page.evaluate(FOOTER), 'waits': page.evaluate(WAITS)}
        setup_browser.capture(page, f'{name}-held')
        page.keyboard.press('Escape')
        page.wait_for_selector('#page-chat .chat-find', state='hidden')
        page.evaluate(FRAMES)
        facts['closed'] = {**page.evaluate(PLACED), 'waits': page.evaluate(WAITS)}
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()
    held = facts['held']
    assert any(point['more'] for point in facts['before']['points']), ('the case: the footer takes presses', facts)
    assert held['waits'], ('no whole place below the sheet: the notice waits', facts)
    assert not any(point['notice'] for point in held['footer']['points']), ('no point of the footer under the notice', facts)
    assert any(point['more'] for point in held['footer']['points']), ('the footer still takes presses', facts)
    assert not facts['closed']['waits'], facts
    _whole_on_screen(facts['closed'])


# A real blocking surface over the open search: the document reader (a modal dialog: its Close, its backdrop) and the
# shared confirmation (an aria-modal portal: its Cancel).
READER = """async () => { const m = await import('/static/modules/document_reader.js');
    window.__reader = m.createDocumentReader({});
    window.__reader.open({ filename: 'notes.md', kind: 'markdown', meta: '1 KB', reader: { url: '/api/files/read?path=notes.md' } }); }"""
BACKDROP = """() => { const box = document.querySelector('dialog.document-reader[open]').getBoundingClientRect();
    return box.left > 12 ? { x: box.left / 2, y: box.top + box.height / 2 } : { x: box.left + box.width / 2, y: box.top / 2 }; }"""


@pytest.mark.parametrize('surface,way', [('reader', 'close'), ('reader', 'backdrop'), ('confirm', 'cancel')])
def test_a_notice_held_by_a_modal_over_search_is_placed_as_the_modal_closes(toast_ui, tmp_path, surface, way):
    """A page notice that arrives while a modal holds the page (toast.js `syncHeld`) over an open search is placed as
    the modal closes, by its Close, its backdrop or its Cancel, none of which moves anything else: it stands below the
    search, whose close keeps its press (owner 30.11.2026: a notice leaves other available controls reachable)."""
    page = _room(toast_ui, 1230, 838)
    name = f'toast-modal-closes-{surface}-{way}-{toast_ui["engine"]}'
    facts = {}
    try:
        facts['own'] = _own_corner(page)
        _search(page)
        if surface == 'reader':
            page.evaluate(READER)
            page.wait_for_selector('dialog.document-reader[open]')
        else:
            page.evaluate(CONFIRM)
            page.wait_for_selector(CONFIRM_OPEN)
        rest(page)
        _notice(page, 'A page notice.')
        rest(page)  # past its arrival
        facts['open'] = {**page.evaluate(PLACED), 'waits': page.evaluate(WAITS)}
        if way == 'close':
            page.locator('dialog.document-reader .document-reader-close').click()
        elif way == 'backdrop':
            point = page.evaluate(BACKDROP)
            page.mouse.click(point['x'], point['y'])
        else:
            page.locator(f'{CONFIRM_OPEN} [data-confirm-cancel]').click()
        page.wait_for_function("() => !document.querySelector('dialog[open], [aria-modal=\"true\"]')")
        page.evaluate(FRAMES)
        facts['closed'] = {**page.evaluate(PLACED), 'waits': page.evaluate(WAITS)}
        setup_browser.capture(page, f'{name}-closed')
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()
    closed = facts['closed']
    assert facts['open']['waits'], ('the case: the modal holds the page', facts)
    assert _crossing(facts['own']['stack'], closed['sheet']), ('the case: at its corner it would cross the search', facts)
    assert not closed['waits'] and closed['stack']['top'] >= closed['sheet']['bottom'], ('placed below the search', facts)
    assert closed['close']['hit'], ("the search's close keeps its press", facts)


# The page's stack as a scroll region (toast.js `markCut`) and whether its empty shadow room takes a press: beside the
# notice in the column's inline padding, and just below it.
REGION = """() => { const stack = document.getElementById('toast-stack'), toast = stack.querySelector('.toast');
    const s = stack.getBoundingClientRect(), t = toast.getBoundingClientRect();
    const takes = (x, y) => { const at = document.elementFromPoint(x, y); return Boolean(at) && stack.contains(at); };
    const side = document.documentElement.dir === 'rtl' ? t.right + (s.right - t.right) / 2 : s.left + (t.left - s.left) / 2;
    return { tabindex: stack.getAttribute('tabindex'), role: stack.getAttribute('role'), beside: takes(side, t.top + t.height / 2),
        below: t.bottom + 6 < s.bottom ? takes(t.left + t.width / 2, t.bottom + 6) : null, stack: s.toJSON(), toast: t.toJSON() }; }"""


def test_one_whole_notice_in_a_tight_column_is_no_scroll_region(toast_ui, tmp_path):
    """A column whose notices all stand whole is no scroll region: no Tab stop, and its empty shadow room takes no press,
    also where the room left above the typing composer is only a little more than its one notice, as on a phone held
    sideways with its keyboard up (toast.js `markCut`: the padding below the last notice is its shadow's room, not words
    to scroll to). The notice stands at its own place here, no sheet open, and the composer ends its column (toast.js
    `placeStack`)."""
    page = _room(toast_ui, 667, 375, VIEWPORT, touch=True)  # a phone held sideways
    name = f'toast-no-region-{toast_ui["engine"]}'
    facts = {'screens': []}
    try:
        _notice(page, 'A page notice.')
        page.evaluate(FRAMES)
        facts['room'] = page.evaluate(PLACED)
        top, height = facts['room']['stack']['top'], facts['room']['notices'][0]['box']['height']
        # A keyboard (for the field) that leaves the column above the typing composer more than the notice's height and
        # less than its shadow's room, found by where that composer then begins (first guessed 60 px tall).
        page.locator('#chat-input').focus()
        screen = int(top + height + 31 + 60)
        for _ in range(4):
            _screen(page, screen)
            rest(page)  # past the composer's folds
            room = page.evaluate(COMPOSER_TOP) - top
            facts['screens'].append([screen, room])
            if height + 0.5 < room < height + 61.5:
                break
            screen += round(height + 31 - room)
        facts['tight'] = {**page.evaluate(PLACED), 'region': page.evaluate(REGION), 'waits': page.evaluate(WAITS),
                          'composer_top': page.evaluate(COMPOSER_TOP)}
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()
    tight = facts['tight']
    assert not tight['waits'] and tight['stack']['top'] == pytest.approx(facts['room']['stack']['top'], abs=0.5), (
        'the case: whole at its own place', facts)
    assert tight['stack']['height'] < tight['notices'][0]['box']['height'] + 62, ('the case: tighter than its shadow room', facts)
    assert tight['notices'][0]['box']['bottom'] <= tight['stack']['bottom'] + 0.5, ('the case: the notice whole in it', facts)
    assert tight['stack']['bottom'] <= tight['composer_top'] + 0.5, ('the composer ends the column', facts)
    _whole_on_screen(tight)
    region = tight['region']
    assert region['tabindex'] is None and region['role'] is None, ('one whole notice is no Tab stop', facts)
    assert not region['beside'] and not region['below'], ('its shadow room takes no press', facts)


# Main's field and Send, the centre of each and what a press there reaches.
COMPOSER_REACH = """() => ['chat-input', 'chat-send'].map((id) => { const el = document.getElementById(id), r = el.getBoundingClientRect();
    const x = r.left + r.width / 2, y = r.top + r.height / 2, at = document.elementFromPoint(x, y);
    return { name: id, x, y, reached: Boolean(at) && el.contains(at), at: at?.closest('#toast-stack') ? 'toast-stack' : at?.id || null }; })"""


# The page's column, its offset and whether it is a scroll region, with what a press at Send and the field reaches.
COLUMN = """() => { const stack = document.getElementById('toast-stack');
    return { scroll: stack.scrollTop, region: stack.getAttribute('role'), notices: stack.querySelectorAll('.toast:not(.is-hiding)').length }; }"""


def _over_notice(page, index=0):
    """The centre of a notice's words: where a wheel or a finger trying to scroll the conversation lands."""
    box = page.locator('#toast-stack .toast-words').nth(index).bounding_box()
    return box['x'] + box['width'] / 2, box['y'] + box['height'] / 2


def _finger(page, x, y, rise=38):
    """A finger dragged up over (x, y), the engine's own touch input (Chromium's protocol; WebKit offers none here)."""
    session = page.context.new_cdp_session(page)
    for kind, dy in (('touchStart', 0), ('touchMove', -8), ('touchMove', -20), ('touchMove', -rise), ('touchEnd', 0)):
        session.send('Input.dispatchTouchEvent', {'type': kind, 'touchPoints': [] if kind == 'touchEnd' else [{'x': x, 'y': y + dy}]})


# The page's first notice as its column shows it: its close (and whether a press at its centre reaches it), where its
# first and its last line end, its lines, and the column's box, scroll region, offset and the offset of its very end.
LINES = """() => { const stack = document.getElementById('toast-stack'), toast = stack.querySelector('.toast:not(.is-hiding)');
    const words = toast.querySelector('.toast-words'), close = toast.querySelector('.toast-dismiss'), style = getComputedStyle(words);
    const line = style.lineHeight.endsWith('px') ? parseFloat(style.lineHeight) : parseFloat(style.lineHeight) * parseFloat(style.fontSize);
    const w = words.getBoundingClientRect(), c = close.getBoundingClientRect(), pad = parseFloat(style.paddingTop);
    const at = document.elementFromPoint(c.left + c.width / 2, c.top + c.height / 2);
    return { close: c.toJSON(), hit: Boolean(at) && close.contains(at), first: w.top + pad + line, last: w.bottom - pad,
        lines: Math.round((w.height - 2 * pad) / line), column: stack.getBoundingClientRect().toJSON(),
        region: stack.getAttribute('role'), scroll: stack.scrollTop, end: stack.scrollHeight - stack.clientHeight }; }"""
# Whether the page's column is scrolled to its very end.
AT_END = "() => { const s = document.getElementById('toast-stack'); return s.scrollTop >= s.scrollHeight - s.clientHeight - 1; }"
# A point inside the column's window over its first notice's words: where a wheel or a finger meets the column.
IN_COLUMN = """() => { const s = document.getElementById('toast-stack').getBoundingClientRect();
    const w = document.querySelector('#toast-stack .toast-words').getBoundingClientRect();
    return [w.left + w.width / 2, Math.max(s.top, w.top) + 8]; }"""
# The first notice's × under a finger: whether a press 1 px inside each edge of its touch minimum, from its centre,
# reaches it (ui.css reach: the column must clip none of it), and whether a press on the words beside it, at its
# height and 2 px inside the words' own edge, stays on the words; its centre and half reach, for a real tap.
CLOSE_REACH = """() => { const toast = document.querySelector('#toast-stack .toast:not(.is-hiding)');
    const close = toast.querySelector('.toast-dismiss'), c = close.getBoundingClientRect();
    const w = toast.querySelector('.toast-words').getBoundingClientRect(), rtl = getComputedStyle(toast).direction === 'rtl';
    const half = parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--touch-target-min')) / 2;
    const x = c.left + c.width / 2, y = c.top + c.height / 2, at = (px, py) => document.elementFromPoint(px, py);
    const hit = (px, py) => at(px, py)?.closest('.toast-dismiss') === close;
    return { half, x, y, edges: [hit(x, y - half + 1), hit(x, y + half - 1), hit(x - half + 1, y), hit(x + half - 1, y)],
        words: Boolean(at(rtl ? w.left + 2 : w.right - 2, y)?.closest('.toast-words')) }; }"""


@pytest.mark.parametrize('direction', ['ltr', 'rtl'])
def test_a_notice_in_a_short_room_leaves_send_and_the_field_reachable(toast_ui, tmp_path, direction):
    """A phone held sideways with its keyboard up leaves the room 180 px of the screen. A synthetic error notice
    long enough to require scrolling shows at once in a column above the typing composer (owner 30.11.2026: a notice
    leaves other available controls reachable): its close and first line stand in it, its later words scroll there with
    the close kept in reach, and a press at the centre of Send and of the field reaches them, in either writing
    direction. A wheel to the column's very end shows its last line and its close there, not only the shadow's room;
    there as at its start the close's whole touch reach (44 px) stands in the column beside the words, and a real tap
    at its edge toward the column's start closes the notice. A one-line notice that fits is no scroll region: a wheel or
    a finger over it moves nothing (a column whose notices fit does not scroll into its shadow's room), and a cut pair of
    notices, which scrolls, shrinks back to one at its start. toast.js `placeStack`, `markCut`, `firstReach`."""
    page = _room(toast_ui, 667, 375, VIEWPORT, saved=history([]), touch=True)
    name = f'toast-short-room-{direction}-{toast_ui["engine"]}'
    facts = {}
    try:
        for _ in range(2):  # twice: the app may re-apply its language's direction once
            page.evaluate('dir => { document.documentElement.dir = dir; }', direction)
            settle(page)
        field = page.locator('#chat-input')
        field.fill('A draft\nwith a second line\nand a third')
        field.focus()
        _screen(page, 180)  # the keyboard up over a phone held sideways
        rest(page)  # past the composer's folds
        failure = (
            'Connection lost before send. Reconnect and try again. '
            'The connection closed before the room could accept this message. Your draft is still in the field. '
            'If you selected files, check that they are still attached before pressing Send. '
            'If the room stays offline, copy the draft before closing the window so you can finish it later.'
        )
        page.evaluate("""async text => { const { showToast } = await import('/static/modules/toast.js');
            window.__failure = showToast(text, 'error', { ttl: 0, haptic: false }); }""", failure)
        rest(page)  # past its arrival
        facts['shown'] = {**page.evaluate(LINES), 'reach': page.evaluate(COMPOSER_REACH), 'waits': page.evaluate(WAITS),
                          'composer_top': page.evaluate(COMPOSER_TOP), 'finger': page.evaluate(CLOSE_REACH)}
        setup_browser.capture(page, name)
        page.mouse.move(*page.evaluate(IN_COLUMN))
        page.mouse.wheel(0, 2000)  # past where its last line ends: to the column's very end
        page.wait_for_function(AT_END, timeout=3000)  # an engine that scrolls smoothly gets there in its own time
        page.evaluate(FRAMES)
        facts['read'] = {**page.evaluate(LINES), 'reach': page.evaluate(COMPOSER_REACH), 'finger': page.evaluate(CLOSE_REACH)}
        setup_browser.capture(page, f'{name}-end')
        page.evaluate('() => window.__failure.dispose()')
        _notice(page, 'Cannot attach file while offline.')
        rest(page)
        facts['whole'] = {**page.evaluate(LINES), 'reach': page.evaluate(COMPOSER_REACH), 'composer_top': page.evaluate(COMPOSER_TOP)}
        x, y = _over_notice(page)
        page.mouse.move(x, y)
        page.mouse.wheel(0, 80)
        page.wait_for_timeout(300)
        facts['wheeled'] = {**page.evaluate(COLUMN), 'reach': page.evaluate(COMPOSER_REACH)}
        if toast_ui['engine'] == 'chromium':
            _finger(page, x, y)
            page.wait_for_timeout(300)
            facts['swiped'] = {**page.evaluate(COLUMN), 'reach': page.evaluate(COMPOSER_REACH)}
        _notice(page, 'A second item to read. ' * 12)
        page.evaluate(FRAMES)
        page.mouse.move(*_over_notice(page))
        page.mouse.wheel(0, 80)
        page.wait_for_timeout(300)
        facts['cut'] = page.evaluate(COLUMN)
        page.evaluate("() => document.querySelector('#toast-stack .toast:last-child').dispose()")
        page.evaluate(FRAMES)
        facts['back'] = {**page.evaluate(COLUMN), 'reach': page.evaluate(COMPOSER_REACH)}
        # Last, as it may take the field's focus: the long notice alone again, read to the column's end, and a real
        # finger at the edge of its stuck ×'s reach toward the column's start.
        page.evaluate("() => document.querySelectorAll('#toast-stack .toast').forEach((toast) => toast.dispose())")
        page.evaluate("""async text => { const { showToast } = await import('/static/modules/toast.js');
            window.__failure = showToast(text, 'error', { ttl: 0, haptic: false }); }""", failure)
        rest(page)
        page.mouse.move(*page.evaluate(IN_COLUMN))
        page.mouse.wheel(0, 2000)
        page.wait_for_function(AT_END, timeout=3000)
        page.evaluate(FRAMES)
        facts['stuck'] = stuck = page.evaluate(CLOSE_REACH)
        page.touchscreen.tap(stuck['x'], stuck['y'] - stuck['half'] + 1)
        page.wait_for_timeout(400)  # past the 180 ms a dismissed notice takes to leave
        facts['tapped'] = page.evaluate('() => !window.__failure.isConnected')
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()
    shown, read, whole = facts['shown'], facts['read'], facts['whole']
    assert not shown['waits'], ('no sheet is open: the failure shows at once', facts)
    assert shown['lines'] >= 2 and shown['last'] > shown['column']['bottom'] + 0.5, ('the case: its words run past the column', facts)
    assert shown['column']['bottom'] <= shown['composer_top'] + 0.5, ('the column ends above the typing composer', facts)
    assert shown['hit'] and shown['close']['bottom'] <= shown['column']['bottom'] + 0.5, ('its close stands in it, pressed', facts)
    assert shown['first'] <= shown['column']['bottom'] + 0.5, ('its first line is read there', facts)
    assert shown['region'] == 'region', ('the rest of its words scroll in the column', facts)
    assert all(control['reached'] for control in shown['reach']), ('Send and the field take their presses', facts)
    assert read['scroll'] > 0 and read['scroll'] >= read['end'] - 1, ('the case: the wheel took the column to its end', facts)
    assert read['column']['top'] - 0.5 <= read['last'] <= read['column']['bottom'] + 0.5, (
        'scrolled to its end, its last line is read in the column', facts)
    assert read['hit'], ('and its close is still pressed', facts)
    assert all(control['reached'] for control in read['reach']), ('Send and the field still answer', facts)
    for state, finger in (('shown', shown['finger']), ('read', read['finger']), ('stuck', facts['stuck'])):
        assert finger['half'] == 22 and finger['edges'] == [True, True, True, True], (
            'a finger reaches the × 22 px from its centre each way: the column clips none of its reach', state, facts)
        assert finger['words'], ('a press on the words beside it stays on the words', state, facts)
    assert facts['tapped'], ('a real tap at the edge of the stuck ×\'s reach closes the notice', facts)
    assert whole['region'] is None and whole['last'] <= whole['column']['bottom'] + 0.5, ('the case: one line, whole', facts)
    assert whole['column']['bottom'] <= whole['composer_top'] + 0.5 and whole['hit'], ('above the composer, its close pressed', facts)
    assert all(control['reached'] for control in whole['reach']), ('Send and the field take their presses', facts)
    for gesture in ('wheeled', 'swiped'):
        if gesture in facts:
            moved = facts[gesture]
            assert moved['scroll'] == 0 and moved['region'] is None, ('a whole notice does not scroll', gesture, facts)
            assert all(control['reached'] for control in moved['reach']), ('Send and the field still answer', gesture, facts)
    assert facts['cut']['region'] == 'region' and facts['cut']['scroll'] > 0, ('a cut column still scrolls', facts)
    back = facts['back']
    assert back['notices'] == 1 and back['scroll'] == 0 and back['region'] is None, ('one whole notice again: at its start', facts)
    assert all(control['reached'] for control in back['reach']), ('Send and the field answer again', facts)


# A timed page notice (1.5 s, which TIMERS counts), kept as `window.__timed`.
TIMED = """async (text) => { const { showToast } = await import('/static/modules/toast.js');
    window.__timed = showToast(text, 'info', { ttl: 1500, haptic: false }); }"""
# The timed notice against the page's column: whether it is mounted, and whether it shows whole in the column's window
# (its top and its words inside the column's box: what toast.js counts as shown).
TIMED_SEEN = """() => { const toast = window.__timed, stack = document.getElementById('toast-stack');
    if (!toast?.isConnected) return { mounted: false, whole: false };
    const s = stack.getBoundingClientRect(), t = toast.getBoundingClientRect();
    const w = toast.querySelector('.toast-words').getBoundingClientRect();
    return { mounted: true, whole: t.top >= s.top - 0.5 && w.bottom <= s.bottom + 0.5 }; }"""


@pytest.mark.parametrize('how', ['scroll', 'room'])
def test_a_timed_notice_cut_below_a_kept_one_keeps_its_time_until_it_shows(toast_ui, tmp_path, how):
    """A phone held sideways with its keyboard up (240 px of the screen): a kept notice (no time of its own, as an
    Update's) fills the page's column above the typing composer, and a timed one that comes next lands below it, cut
    by the column's end. Its time does not run while it cannot be read or its close reached, so it never goes unseen
    (#4796; toast.js `keepTime`). Brought whole into the column by its reader's scroll, or by the room the keyboard gives
    back as it goes down, it shows, and only then its time starts: it leaves by itself, the kept one staying. Timers are
    counted, not raced."""
    page = _room(toast_ui, 667, 375, VIEWPORT, touch=True)
    name = f'toast-cut-time-{how}-{toast_ui["engine"]}'
    facts = {}
    try:
        page.evaluate(TIMERS)
        field = page.locator('#chat-input')
        field.fill('A draft')
        field.focus()
        _screen(page, 240)  # the keyboard up over a phone held sideways
        rest(page)  # past the composer's folds
        # Two or three lines: past the room's 59 px column, both fit the column the keyboard's going down leaves.
        _notice(page, 'An update is ready to install. ' * 3)
        page.evaluate(TIMED, 'A timed notice below the kept one.')
        rest(page)  # past their arrival
        facts['cut'] = {**page.evaluate(COLUMN), 'waits': page.evaluate(WAITS), 'timed': page.evaluate(TIMED_SEEN),
                        'counting': page.evaluate('window.__ttl.size')}
        if how == 'scroll':
            page.evaluate(TO_LAST)  # its reader scrolls the column to it
        else:
            _screen(page, 375)  # the keyboard goes down: the column has its room back
        page.wait_for_function('() => window.__ttl.size === 1', timeout=5000)  # its time starts once it shows
        facts['shown'] = {**page.evaluate(COLUMN), 'timed': page.evaluate(TIMED_SEEN)}
        page.wait_for_function('() => !window.__timed.isConnected', timeout=5000)  # its own 1.5 s
        facts['after'] = page.evaluate(COLUMN)
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()
    cut, shown = facts['cut'], facts['shown']
    assert not cut['waits'] and cut['notices'] == 2 and cut['region'] == 'region', ('the case: a cut column', facts)
    assert cut['timed']['mounted'] and not cut['timed']['whole'], ('the case: the timed notice cut below', facts)
    assert cut['counting'] == 0, ('cut, its time does not run', facts)
    assert shown['timed']['mounted'] and shown['timed']['whole'], ('its time starts once it shows whole', facts)
    assert facts['after']['notices'] == 1, ('it left by itself; the kept notice stays', facts)


# Main's field, "+" and Send: the centre of each and what a press there reaches.
COMPOSER_PRESSES = """() => ['chat-input', 'chat-plus', 'chat-send'].map((id) => { const el = document.getElementById(id);
    const r = el.getBoundingClientRect(), x = r.left + r.width / 2, y = r.top + r.height / 2, at = document.elementFromPoint(x, y);
    return { name: id, x, y, reached: Boolean(at) && el.contains(at) }; })"""
# The presses that reach the composer's controls, as they arrive (before a control or a notice acts); Send's is kept
# from sending.
PRESS_TRAP = """() => { window.__pressed = [];
    document.addEventListener('click', (event) => { const el = event.target.closest?.('#chat-input, #chat-plus, #chat-send');
        if (!el) return;
        window.__pressed.push(el.id);
        if (el.id === 'chat-send') { event.preventDefault(); event.stopPropagation(); } }, true); }"""
LONG_NOTICE = 'A notice long enough to wrap its words inside the room, so that its width is its own and not its words.'
PLUS_OPEN = "() => document.getElementById('chat-plus').getAttribute('aria-expanded')"


def _edges(box):
    return box['left'], box['top'], box['right'], box['bottom']


@pytest.mark.parametrize('width,height,touch,count', [
    (390, 844, True, 8), (844, 390, True, 8), (820, 1180, True, 8), (1280, 800, False, 8), (844, 390, True, 2),
], ids=['phone', 'sideways', 'tablet', 'desk', 'sideways-wide-sidebar-two'])
def test_page_notices_end_above_the_composer_and_leave_its_presses_and_their_own(
        toast_ui, tmp_path, width, height, touch, count):
    """With no sheet open the page's notices end above Main's composer on every screen (owner 30.11.2026: a notice
    leaves other available controls reachable): a press on the field, "+" and Send reaches each, "+" opening its menu;
    in a cut column, the last notice scrolled to has its Retry and × reached, Retry running once, and back at
    the start the first notice's × closes it alone. This includes two kept notices beside a wide sidebar in landscape.
    On the desk a notice keeps its own 420 px. A phone keyboard that
    leaves the column no room above the composer for a notice's close holds the column, as a modal would, with the field
    and Send taking their presses; once the keyboard goes down every notice shows again (toast.js placeStack)."""
    page = _room(toast_ui, width, height, VIEWPORT, touch=touch)
    name = f'toast-above-composer-{width}x{height}-{toast_ui["engine"]}{"-wide-sidebar-two" if count == 2 else ""}'
    facts = {'presses': []}
    try:
        if count == 2:
            page.evaluate(SIDEBAR, '500px')
            page.locator('#chat-input').fill('A draft')
        for i in range(count):
            action = 'Start it' if count == 2 and i == 0 else 'Retry'
            _notice(page, f'{LONG_NOTICE} ({i + 1} of {count})', action=action)
        rest(page)  # past their arrival
        facts['shown'] = {**page.evaluate(PLACED), 'column': page.evaluate(COLUMN), 'composer_top': page.evaluate(COMPOSER_TOP)}
        if count == 2:
            facts['sidebar'] = page.evaluate("""() => ({layout: document.documentElement.dataset.layout,
                right: document.getElementById('primary-sidebar').getBoundingClientRect().right,
                labels: Array.from(document.querySelectorAll('#toast-stack .toast-action'), el => el.textContent)})""")
        setup_browser.capture(page, name)
        page.evaluate(PRESS_TRAP)
        for control in ('chat-input', 'chat-plus', 'chat-send'):  # each read where it stands as it is pressed
            press = next(each for each in page.evaluate(COMPOSER_PRESSES) if each['name'] == control)
            facts['presses'].append(press)
            _press_at(page, (press['x'], press['y'], press['x'], press['y']), touch)
            if control == 'chat-plus':
                facts['plus'] = page.evaluate(PLUS_OPEN)
                page.keyboard.press('Escape')
                page.wait_for_function(f"() => ({PLUS_OPEN})() === 'false'")
                rest(page)
        facts['pressed'] = page.evaluate('() => window.__pressed')
        page.evaluate(TO_LAST)
        rest(page)
        facts['last'] = {**page.evaluate(PLACED), 'column': page.evaluate(COLUMN), 'composer_top': page.evaluate(COMPOSER_TOP)}
        retry, close = facts['last']['notices'][-1]['parts']
        _press_at(page, _edges(retry['box']), touch)
        page.wait_for_timeout(200)  # past the notice's leaving
        facts['retried'] = {**page.evaluate(COLUMN), 'acted': page.evaluate('() => window.__acted || 0')}
        page.evaluate("() => { document.getElementById('toast-stack').scrollTop = 0; }")
        rest(page)
        facts['start'] = page.evaluate(PLACED)
        if count == 2:
            facts['remaining_action'] = page.locator('#toast-stack .toast-action').all_text_contents()
        _press_at(page, _edges(facts['start']['notices'][0]['parts'][1]['box']), touch)
        page.wait_for_timeout(200)
        facts['closed'] = {**page.evaluate(COLUMN), 'acted': page.evaluate('() => window.__acted || 0')}
        if width < 720:  # a phone: its keyboard comes up over the field
            page.locator('#chat-input').focus()
            _screen(page, 120)
            rest(page)
            facts['no_room'] = {**page.evaluate(COLUMN), 'waits': page.evaluate(WAITS), 'reach': page.evaluate(COMPOSER_REACH),
                                'composer_top': page.evaluate(COMPOSER_TOP)}
            _screen(page, height)
            rest(page)
            facts['room_again'] = {**page.evaluate(PLACED), 'column': page.evaluate(COLUMN), 'waits': page.evaluate(WAITS),
                                   'composer_top': page.evaluate(COMPOSER_TOP)}
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()
    shown, last = facts['shown'], facts['last']
    assert shown['column']['notices'] == count, ('the case: both kept notices or all eight', facts)
    if count == 2:
        assert facts['sidebar']['layout'] == 'docked' and shown['stack']['left'] >= facts['sidebar']['right'] - 0.5, facts
        assert facts['sidebar']['labels'] == ['Start it', 'Retry'] and facts['remaining_action'] == ['Start it'], facts
        assert all(part['hit'] for part in facts['start']['notices'][0]['parts']), ('Start it and its × are reachable', facts)
    else:
        assert shown['column']['region'] == 'region', ('the case: a cut column of eight', facts)
    assert shown['stack']['bottom'] <= shown['composer_top'] + 0.5, ('the column ends above the composer', facts)
    assert all(press['reached'] for press in facts['presses']), ('the field, "+" and Send are what a press there meets', facts)
    assert facts['pressed'] == ['chat-input', 'chat-plus', 'chat-send'], ('each press reached its own control', facts)
    assert facts['plus'] == 'true', ('"+" opened its menu', facts)
    end = last['notices'][-1]
    if count == 8:
        assert last['column']['scroll'] > 0, ('the case: the column scrolled to its last notice', facts)
    assert end['box']['bottom'] <= last['stack']['bottom'] + 0.5, ('the last notice fits after scrolling', facts)
    assert last['stack']['bottom'] <= last['composer_top'] + 0.5, ('still above the composer', facts)
    assert retry['hit'] and close['hit'], ('its Retry and × take their presses', facts)
    assert facts['retried']['acted'] == 1 and facts['retried']['notices'] == count - 1, ('Retry ran once; its notice left', facts)
    assert facts['closed']['acted'] == 1 and facts['closed']['notices'] == count - 2, ('the first × closed its notice alone', facts)
    if not touch:
        assert all(abs(notice['box']['width'] - 420) < 0.5 for notice in shown['notices']), ('its own 420 px', facts)
    if width < 720:
        no_room, again = facts['no_room'], facts['room_again']
        reach = shown['notices'][0]['parts'][1]['box']['bottom'] - shown['stack']['top']  # the first notice's close
        assert no_room['composer_top'] < shown['stack']['top'] + reach, ('the case: no room for a close above it', facts)
        assert no_room['waits'] and no_room['notices'] == 6, ('the column waits, its notices kept', facts)
        assert all(control['reached'] for control in no_room['reach']), ('the field and Send take their presses', facts)
        assert not again['waits'] and again['column']['notices'] == 6, ('the keyboard down: every notice shows again', facts)
        assert again['stack']['bottom'] <= again['composer_top'] + 0.5, ('above the composer', facts)


# Main's saved conversation on a desk: thirty replies, each wrapping across the feed's measure with its words in another
# order (so their starts fall all along a line), each with its saved address, so a selection in it offers Reply to quote.
TIDE = ('harbour lantern swung above quay while gulls circled nets ropes ferries tide tables weather notes mooring lists '
        'filled ledger page after page until evening watch began quietly').split()


def _addressed(data):
    """Each saved reply with its address in Main, as saved rows carry it (Reply to quote needs one)."""
    for n, row in enumerate(data['messages']):
        row['row_address'] = f"row:1@{row['ts']}#{n:012x}"
    return data


QUOTED = _addressed(history([f'Saved reply {i}. ' + ' '.join(TIDE[i % len(TIDE):] + TIDE[:i % len(TIDE)]) + '.'
                             for i in range(30)]))
# The words of Main's saved replies that a press reaches at their middle (above the composer, outside the page's
# column), each with its box: where the mouse selects one.
WORDS = """() => { const column = document.getElementById('toast-stack').getBoundingClientRect();
    const end = document.querySelector('#page-chat #chat-input-area').getBoundingClientRect().top - 24, out = [];
    for (const body of document.querySelectorAll('#chat-messages .chat-bubble[data-row-address^="row:"] .message[data-reply-body]')) {
        const walk = document.createTreeWalker(body, NodeFilter.SHOW_TEXT);
        for (let node = walk.nextNode(); node; node = walk.nextNode()) {
            for (const m of node.data.matchAll(/\\b[a-z]{4,}\\b/g)) {
                const range = document.createRange(); range.setStart(node, m.index); range.setEnd(node, m.index + m[0].length);
                const rects = range.getClientRects(); if (rects.length !== 1) continue;
                const r = rects[0], x = (r.left + r.right) / 2, y = (r.top + r.bottom) / 2;
                if (r.top < 0 || r.bottom > end || (x > column.left && x < column.right && y > column.top && y < column.bottom)) continue;
                const at = document.elementFromPoint(x, y);
                if (at && body.contains(at)) out.push({ word: m[0], left: r.left, right: r.right, top: r.top, bottom: r.bottom });
            } } }
    return out; }"""
# The point toast.js tests to know Main's composer is shown (composersAcross: the middle of where the page's column and
# the composer cross, at the composer's middle height) and the first thing there outside the column ('quote' for a
# selection's Reply to quote), with the selection, its first box and the button's box.
AIM = """() => { const stack = document.getElementById('toast-stack'), at = stack.getBoundingClientRect();
    const box = document.querySelector('#page-chat .chat-input-wrap').getBoundingClientRect();
    const x = (Math.max(box.left, at.left) + Math.min(box.right, at.right)) / 2, y = box.top + box.height / 2;
    const over = document.elementsFromPoint(x, y).find((node) => !stack.contains(node) && !node.closest('.ui-popup'));
    const button = document.querySelector('.chat-reply-selection-action'), selection = getSelection();
    const word = selection.rangeCount ? selection.getRangeAt(0).getClientRects()[0] : null;
    return { x, y, over: !over ? null : over.closest('.chat-reply-selection-action') ? 'quote' : over.id || String(over.className),
        selected: selection.toString().trim(), word: word ? word.toJSON() : null, button: button ? button.getBoundingClientRect().toJSON() : null }; }"""
# Five frames in a row without the selection's first box or its Reply to quote moving: a wheel's scroll has ended.
SETTLED = """() => new Promise((done) => { let last = null, same = 0;
    const read = () => { const s = getSelection(), b = document.querySelector('.chat-reply-selection-action');
        const r = s.rangeCount ? s.getRangeAt(0).getClientRects()[0] : null;
        return JSON.stringify([r && r.top, b && b.getBoundingClientRect().top]); };
    const tick = () => { const now = read(); same = now === last ? same + 1 : 0; last = now;
        if (same >= 5) done(); else requestAnimationFrame(tick); };
    requestAnimationFrame(tick); })"""
# Whether the selection's first box has left `top`: the wheel's scroll has begun.
MOVED = """(top) => { const s = getSelection(), r = s.rangeCount ? s.getRangeAt(0).getClientRects()[0] : null;
    return Boolean(r) && Math.abs(r.top - top) > 0.5; }"""


def _select_word(page, word):
    """The mouse pressed at a word's start and released at its end: the engine's own selection of that word."""
    y = (word['top'] + word['bottom']) / 2
    page.mouse.move(word['left'] + 0.5, y)
    page.mouse.down()
    page.mouse.move(word['right'] - 0.5, y, steps=8)
    page.mouse.up()
    page.wait_for_function('(w) => getSelection().toString().trim() === w', arg=word['word'])
    page.evaluate(SETTLED)


def test_a_selections_reply_to_quote_over_the_composer_leaves_the_column_ending_above_it(toast_ui, tmp_path):
    """A desk conversation of saved replies (each offers Reply to quote). A word selected with the mouse, then the
    feed wheeled back until the selection's Reply to quote (a floating command over the feed: DESIGN §10, it leaves other
    available controls reachable) stands where toast.js tests whether the page's column crosses Main's composer. Seven
    more notices then end their column above the composer, the field and Send taking their presses. Before, that button
    read as something covering the composer: the column ran on over it and Send (review M1; toast.js composersAcross)."""
    page = _room(toast_ui, 1280, 640, saved=QUOTED)
    name = f'toast-quote-over-composer-{toast_ui["engine"]}'
    facts = {}
    try:
        page.locator('#chat-messages [data-history-id="chat:29"]').wait_for()
        _notice(page, f'{LONG_NOTICE} (1 of 8)', action='Retry')
        rest(page)  # past its arrival: the column's box
        words = facts['words'] = page.evaluate(WORDS)
        assert words, ('the case: saved replies a press reaches', facts)
        _select_word(page, min(words, key=lambda word: word['left']))  # the button's size, read far from the point
        aim = facts['first'] = page.evaluate(AIM)
        assert aim['button'], ('the case: a selected word offers Reply to quote', facts)
        width, height = aim['button']['width'], aim['button']['height']
        # A word whose Reply to quote, standing at its start, spans the point across (6 px either side)...
        target = facts['target'] = next((word for word in page.evaluate(WORDS)
                                         if aim['x'] - width + 6 <= word['left'] <= aim['x'] - 6), None)
        assert target, ('the case: a word whose Reply to quote spans the point across', facts)
        _select_word(page, target)
        # ...wheeled down under the composer until the button's middle meets the composer's middle (its top `height` + 4
        # above the word: toast.js reads there).
        goal = aim['y'] + 4 + height / 2
        feed = page.locator('#chat-messages').bounding_box()
        page.mouse.move(feed['x'] + 40, feed['y'] + 160)  # over the feed's rows, clear of the column and the composer
        facts['wheels'] = []
        for _ in range(3):
            now = page.evaluate(AIM)
            delta = now['word']['top'] - goal if now['word'] else 0
            if now['over'] == 'quote' or abs(delta) < 1:
                break
            facts['wheels'].append(delta)
            page.mouse.wheel(0, delta)  # back toward older replies: the word moves down by as much
            page.wait_for_function(MOVED, arg=now['word']['top'])
            page.evaluate(SETTLED)
        facts['quote'] = page.evaluate(AIM)
        assert facts['quote']['over'] == 'quote' and facts['quote']['selected'] == target['word'], (
            'the case: the selection\'s Reply to quote stands at the point toast.js tests', facts)
        for i in range(1, 8):
            _notice(page, f'{LONG_NOTICE} ({i + 1} of 8)', action='Retry')
        rest(page)  # past their arrival
        facts['after'] = {**page.evaluate(PLACED), 'column': page.evaluate(COLUMN), 'composer_top': page.evaluate(COMPOSER_TOP),
                          'reach': page.evaluate(COMPOSER_REACH), 'aim': page.evaluate(AIM)}
        setup_browser.capture(page, name)
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()
    after = facts['after']
    assert after['aim']['over'] == 'quote' and after['column']['notices'] == 8, ('the case held as they came', facts)
    assert after['stack']['bottom'] <= after['composer_top'] + 0.5, ('the column ends above the composer', facts)
    assert all(control['reached'] for control in after['reach']), ('the field and Send take their presses', facts)


# Main's saved conversation, long enough on a phone to read back through: forty-four replies of a few lines each.
SAVED = history([f'Saved reply {i}. A saved conversation line that wraps across the narrow phone column, twice over.'
                 for i in range(44)])
FEED_BACK = 'f => { f.scrollTop = Math.max(0, f.scrollHeight - f.clientHeight - 440); }'  # 440 px back from the latest
FEED_END = 'f => { f.scrollTop = f.scrollHeight; }'
DOWN_SHOWN = '#page-chat .chat-scroll-bottom-btn.visible'
# Every frame from the next one until they are read (DOWN_FRAMES_READ): whether Main's ↓ is shown and at what opacity,
# whether a press at its centre reaches it, and how far above its top the page's column ends.
DOWN_FRAMES = """() => { const down = document.querySelector('#page-chat .chat-scroll-bottom-btn');
    const stack = document.getElementById('toast-stack'), frames = window.__downFrames = [];
    const count = () => {
        if (window.__downFrames !== frames || frames.length >= 600) return;
        const r = down.getBoundingClientRect();
        const at = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
        // rAF can see the new viewport before ResizeObserver delivers its layout. For an already visible button,
        // distinguish that pre-delivery measurement from a frame that had the new composer geometry reported.
        const reported = window.__downComposerResize;
        const area = down.closest('#chat-input-area');
        const composerReported = reported?.viewport === innerWidth
            && Math.abs(area.offsetWidth - reported.box.inlineSize) <= 0.5
            && Math.abs(area.offsetHeight - reported.box.blockSize) <= 0.5;
        frames.push({ shown: down.classList.contains('visible'), opacity: getComputedStyle(down).opacity,
            reached: Boolean(at) && down.contains(at), gap: r.top - stack.getBoundingClientRect().bottom,
            viewport: innerWidth, composerReported });
        requestAnimationFrame(count);
    };
    requestAnimationFrame(count); }"""
DOWN_FRAMES_READ = '() => { const frames = window.__downFrames; window.__downFrames = null; return frames; }'
# How toast.js answers ↓ shown or hidden (`downMoved`, its class watch, known by its name): how often it answered, the
# boxes it read and the points it tested meanwhile, and the points toast.js tested from anywhere (its placements), each
# counted since the last read of them (DOWN_READ).
DOWN_READS = """(() => { const Native = window.MutationObserver;
    const seen = window.__downReads = { calls: 0, reads: 0, hits: 0 };
    let inside = 0;
    if (Native) window.MutationObserver = class extends Native {
        constructor(deliver) {
            super(deliver.name !== 'downMoved' ? deliver : function (...args) {
                seen.calls += 1;
                inside += 1;
                try { return deliver.apply(this, args); } finally { inside -= 1; }
            });
        }
    };
    const count = (proto, name, placing) => { const native = proto[name];
        proto[name] = function (...args) {
            if (inside) seen.reads += 1;
            if (placing && String(new Error().stack).includes('/toast.js')) seen.hits += 1;
            return native.apply(this, args);
        }; };
    count(Element.prototype, 'getBoundingClientRect', false);
    count(Document.prototype, 'elementFromPoint', false);
    count(Document.prototype, 'elementsFromPoint', true); })()"""
DOWN_READ = """() => { const seen = { ...window.__downReads };
    Object.assign(window.__downReads, { calls: 0, reads: 0, hits: 0 }); return seen; }"""


@pytest.mark.parametrize('reduce', [False, True], ids=['motion', 'reduced'])
def test_down_shown_over_settled_notices_is_never_drawn_under_their_column(toast_ui, tmp_path, reduce):
    """A phone conversation with a draft and eight settled notices, their column ending at the composer across where ↓
    stands. Reading back shows ↓ by its class alone (at once under reduced motion): no box resizes and, without a
    motion, none ends. Every frame it is shown, from the first, the column ends above it and a press at its centre
    reaches it; back at the latest ↓ leaves and the column reaches its settled end again, on a second pass too. The
    feed shows and hides ↓ as it scrolls, so toast.js answers that without reading a box or testing a point: where ↓
    would end the column was measured when it was placed (#4796; toast.js `downMoved`, `placeStack`)."""
    page = _room(toast_ui, 390, 844, DOWN_READS, saved=SAVED, touch=True)
    if reduce:
        page.emulate_media(reduced_motion='reduce')
    name = f'toast-down-over-settled-notices-{toast_ui["engine"]}-{"reduced" if reduce else "motion"}'
    feed = page.locator('#chat-messages')
    facts = {'engine': toast_ui['engine'], 'reduce': reduce, 'passes': []}
    try:
        page.locator('#chat-messages [data-history-id="chat:43"]').wait_for()
        page.locator('#chat-input').fill('A draft I still want to send.')
        feed.evaluate(FEED_END)
        page.wait_for_selector(DOWN_SHOWN, state='detached')
        for i in range(8):
            _notice(page, f'{LONG_NOTICE} ({i + 1} of 8)', action='Retry')
        rest(page)  # the notices settled
        facts['settled'] = {**page.evaluate(PLACED), 'down': page.evaluate(DOWN), 'column': page.evaluate(COLUMN),
                            'composer_top': page.evaluate(COMPOSER_TOP)}
        for _ in range(2):
            page.evaluate(DOWN_READ)  # counted from this pass on
            page.evaluate(DOWN_FRAMES)
            feed.evaluate(FEED_BACK)
            page.wait_for_selector(DOWN_SHOWN, state='attached')
            rest(page)  # ↓ shown, at rest
            back = {'down': page.evaluate(DOWN), 'waits': page.evaluate(WAITS), 'column': page.evaluate(COLUMN),
                    'frames': page.evaluate(DOWN_FRAMES_READ)}
            if not facts['passes']:
                setup_browser.capture(page, name)
            feed.evaluate(FEED_END)
            page.wait_for_selector(DOWN_SHOWN, state='detached')
            rest(page)
            facts['passes'].append({'back': back, 'latest': {**page.evaluate(PLACED), 'waits': page.evaluate(WAITS)},
                                    'reads': page.evaluate(DOWN_READ)})
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()
    settled = facts['settled']
    down, stack = settled['down']['box'], settled['stack']
    assert settled['column']['notices'] == 8 and settled['column']['region'] == 'region', (
        'the case: a cut column of eight', facts)
    assert not settled['down']['shown'] and stack['bottom'] <= settled['composer_top'] + 0.5, (
        'the case: at the latest the column ends at the composer', facts)
    assert stack['bottom'] > down['top'] + 0.5 and down['left'] < stack['right'] and stack['left'] < down['right'], (
        'the case: where ↓ stands lies inside that column', facts)
    for each in facts['passes']:
        back, latest = each['back'], each['latest']
        shown = [frame for frame in back['frames'] if frame['shown']]
        assert shown and back['down']['shown'] and back['down']['reached'], (
            'reading back shows ↓ and a press reaches it', facts)
        assert all(frame['reached'] and frame['gap'] >= -0.5 for frame in shown), (
            'every frame ↓ is shown the column ends above it and a press at its centre reaches it', facts)
        assert not back['waits'] and back['column']['notices'] == 8, ('every notice still shows', facts)
        assert not latest['waits'] and abs(latest['stack']['bottom'] - stack['bottom']) <= 0.5, (
            'back at the latest the column reaches its settled end again', facts)
        assert each['reads']['calls'] >= 2 and each['reads']['reads'] == 0, (
            'shown and hidden as the feed scrolls, ↓ has toast.js read no box and test no point', facts)


# The page's resize-loop errors, the delivered border box of Main's composer, and how often a native ResizeObserver
# delivery shows Main's ↓. Deliveries are passed on unchanged.
DOWN_IN_RESIZE = """(() => { const Native = window.ResizeObserver, errors = window.__pageErrors = [];
    window.__downShownInResize = 0;
    addEventListener('error', (event) => errors.push(String(event.message)));
    const down = () => Boolean(document.querySelector('#page-chat .chat-scroll-bottom-btn')
        ?.classList.contains('visible'));
    if (Native) window.ResizeObserver = class extends Native {
        constructor(deliver) {
            super(function (entries, observer) {
                const before = down();
                try { deliver.call(this, entries, observer); }
                finally {
                    if (!before && down()) window.__downShownInResize += 1;
                    const box = entries.find(({ target }) => target.id === 'chat-input-area')?.borderBoxSize?.[0];
                    if (box) window.__downComposerResize = { viewport: innerWidth, box };
                }
            });
        }
    }; })()"""
FEED_NEAR = 'f => { f.scrollTop = f.scrollHeight - f.clientHeight - 40; }'  # 40 px from the latest, not following it
DOWN_FADED = "() => getComputedStyle(document.querySelector('#page-chat .chat-scroll-bottom-btn')).opacity === '0'"
FEED_AT_LATEST = """() => { const f = document.getElementById('chat-messages');
    return f.scrollHeight - f.clientHeight - f.scrollTop <= 2; }"""


@pytest.mark.parametrize('initially_shown', [False, True], ids=['appears-on-resize', 'already-visible'])
def test_down_shown_by_a_narrowing_window_is_reached_over_settled_notices_without_a_resize_loop(
        toast_ui, tmp_path, initially_shown):
    """Eight settled notices and a window narrowing from 390 to 320 px. Near the latest the rewrapped rows make ↓
    appear in the feed's own resize delivery (chat_row_sleep.js; WebKit 26.5 trace, 13.12.2026). Further back, ↓ is
    already shown and moves without a class change. In both cases the first frame with the new placement leaves ↓
    reachable, nothing reports a resize loop, and a press brings the latest back without touching a notice."""
    page = _room(toast_ui, 390, 844, DOWN_IN_RESIZE, saved=SAVED, touch=True)
    feed = page.locator('#chat-messages')
    name = f'toast-down-in-narrowing-window-{toast_ui["engine"]}{"-already-visible" if initially_shown else ""}'
    facts = {'engine': toast_ui['engine'], 'initially_shown': initially_shown}
    try:
        page.locator('#chat-messages [data-history-id="chat:43"]').wait_for()
        page.locator('#chat-input').fill('A draft I still want to send.')
        feed.evaluate(FEED_END)
        page.wait_for_selector(DOWN_SHOWN, state='detached')
        for i in range(8):
            _notice(page, f'{LONG_NOTICE} ({i + 1} of 8)', action='Retry')
        feed.evaluate(FEED_BACK)  # past the reach of following: it ends
        page.wait_for_selector(DOWN_SHOWN, state='attached')
        rest(page)
        if not initially_shown:
            feed.evaluate(FEED_NEAR)  # a scroll of the page's own, which does not take following up again
            page.wait_for_selector(DOWN_SHOWN, state='detached')
            rest(page)
            page.wait_for_function(DOWN_FADED)
        facts['before'] = {'down': page.evaluate(DOWN), 'column': page.evaluate(COLUMN),
                           'stack': page.evaluate(PLACED)['stack']}
        page.evaluate(DOWN_FRAMES)
        page.set_viewport_size({'width': 320, 'height': 844})
        page.wait_for_selector(DOWN_SHOWN, state='attached')
        rest(page)
        facts['frames'] = page.evaluate(DOWN_FRAMES_READ)
        facts['after'] = {'down': page.evaluate(DOWN), 'column': page.evaluate(COLUMN), 'waits': page.evaluate(WAITS),
                          'shown_in_resize': page.evaluate('() => window.__downShownInResize')}
        down = facts['after']['down']['box']
        page.mouse.click(down['x'] + down['width'] / 2, down['y'] + down['height'] / 2)
        page.wait_for_selector(DOWN_SHOWN, state='detached')
        page.wait_for_function(FEED_AT_LATEST)
        facts['pressed'] = {'acted': page.evaluate('() => window.__acted || 0'), 'column': page.evaluate(COLUMN)}
        facts['errors'] = page.evaluate('() => window.__pageErrors')
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()
    before, after = facts['before'], facts['after']
    down, stack = before['down']['box'], before['stack']
    assert before['column']['notices'] == 8 and before['column']['region'] == 'region', ('the case: cut, eight', facts)
    if initially_shown:
        assert before['down']['shown'] and before['down']['reached'] and stack['bottom'] <= down['top'] + 0.5, (
            'the case: ↓ already shows and the column leaves it reachable', facts)
    else:
        assert not before['down']['shown'], ('the case: ↓ not shown 40 px from the latest', facts)
        assert stack['bottom'] > down['top'] + 0.5 and down['left'] < stack['right'] and stack['left'] < down['right'], (
            'the case: where ↓ stands lies inside that column', facts)
    if toast_ui['engine'] == 'webkit':
        assert after['down']['box']['top'] < down['top'] - 0.5, ('the case: narrowing raises ↓', facts)
        if not initially_shown:
            assert after['shown_in_resize'] >= 1, ('the case: a ResizeObserver delivery shows ↓, as traced', facts)
    shown = [frame for frame in facts['frames'] if frame['shown']]
    if initially_shown:
        shown = [frame for frame in shown if frame['viewport'] == 320 and frame['composerReported']]
    assert shown and after['down']['shown'] and after['down']['reached'], (
        'the narrower window shows ↓ and a press reaches it', facts)
    assert all(frame['reached'] and frame['gap'] >= -0.5 for frame in shown), (
        'every frame ↓ is shown the column ends above it and a press at its centre reaches it', facts)
    assert not after['waits'] and after['column']['notices'] == 8, ('every notice still shows', facts)
    assert not [error for error in facts['errors'] if 'ResizeObserver loop' in error], ('no resize loop', facts)
    assert facts['pressed']['acted'] == 0 and facts['pressed']['column']['notices'] == 8, (
        'the press brought the latest back and ran no notice\'s action', facts)


def test_an_arriving_notice_keeps_the_readers_place_in_a_lowered_column(toast_ui, tmp_path):
    """A reader scrolled down the page's column of notices, lowered below an open search, keeps their place when
    another notice arrives (toast.js measures the stack's own place without losing the column's scroll)."""
    page = _room(toast_ui, 375, 667, search=REEDS)
    name = f'toast-arrival-keeps-place-{toast_ui["engine"]}'
    facts = {}
    try:
        _search(page, 'reeds')
        for i in range(8):
            _notice(page, f'Kept notice {i + 1} of the column, a line long enough to wrap once on a phone.')
        page.evaluate(FRAMES)
        facts['read'] = page.evaluate("() => { const s = document.getElementById('toast-stack'); s.scrollTop = s.scrollHeight;"
                                      " return { scroll: s.scrollTop, cut: s.scrollHeight > s.clientHeight }; }")
        facts['before'] = page.evaluate(PLACED)
        _notice(page, 'One more notice arrives while the reader reads.')
        page.evaluate(FRAMES)
        facts['arrived'] = page.evaluate(PLACED)
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()
    before = facts['before']
    assert before['stack']['top'] >= before['sheet']['bottom'], ('the case: the column stands below the search', facts)
    assert facts['read']['cut'] and facts['read']['scroll'] > 0, ('the case: the column is read past its start', facts)
    assert abs(facts['arrived']['scroll'] - facts['read']['scroll']) <= 1, ("an arrival keeps the reader's place", facts)


def _crossing(a, b):
    return a['left'] < b['right'] and b['left'] < a['right'] and a['top'] < b['bottom'] and b['top'] < a['bottom']


SIDEBAR = "w => document.documentElement.style.setProperty('--sidebar-width', w)"


def test_page_notices_follow_an_open_search_that_moves_with_its_room(toast_ui, tmp_path):
    """The stack stands below an open search only while they would cross: a sidebar dragged wider slides the
    fixed-width sheet under the notice with no size of its own changing, and back (toast.js watches the box each room
    sheet is laid out in)."""
    page = _room(toast_ui, 1920, 900)
    name = f'toast-search-moves-{toast_ui["engine"]}'
    facts = {}
    try:
        page.evaluate(SIDEBAR, '260px')
        _notice(page, 'The document is ready.')  # it reaches the search itself; a shorter one stands beside it
        page.evaluate(FRAMES)
        facts['own'] = page.evaluate(PLACED)
        _search(page)
        facts['narrow'] = page.evaluate(PLACED)
        page.evaluate(SIDEBAR, '520px')
        page.evaluate(FRAMES)
        facts['wide'] = page.evaluate(PLACED)
        setup_browser.capture(page, f'{name}-wide')
        page.evaluate(SIDEBAR, '260px')
        page.evaluate(FRAMES)
        facts['narrow_again'] = page.evaluate(PLACED)
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()
    own, alone = facts['own']['stack'], facts['own']['notices'][0]['box']
    assert not _crossing(facts['narrow']['sheet'], alone), ('the case: with a narrow sidebar they stand apart', facts)
    assert facts['narrow']['stack']['top'] == pytest.approx(own['top'], abs=0.5), facts
    assert _crossing(facts['wide']['sheet'], alone), ('the case: a wider sidebar slides the sheet under the notice itself', facts)
    assert facts['wide']['sheet']['width'] == pytest.approx(facts['narrow']['sheet']['width'], abs=0.5), facts
    assert facts['wide']['stack']['top'] >= facts['wide']['sheet']['bottom'], ('the notice stands below the moved sheet', facts)
    assert facts['narrow_again']['stack']['top'] == pytest.approx(own['top'], abs=0.5), ('back at its corner', facts)


# A docked page with a wide sidebar (Telegram's host simulated as host_telegram.js publishes it: its mode on the root and
# asymmetric side insets), one long notice with its action or eight of them cut into a scrolling column read to its
# end. `unbound` lifts the docked bound, so the same page shows the case it guards. Sides are the sidebar's end and the
# column's start: physical right and left in a left-to-right interface, mirrored otherwise.
BESIDE_SIDEBAR = """async ({ dir, host, count, unbound }) => {
    const root = document.documentElement;
    root.dir = dir;
    for (const [side, px] of [['left', '12px'], ['right', '24px']]) {
        if (host) root.style.setProperty(`--tg-safe-area-inset-${side}`, px);
        else root.style.removeProperty(`--tg-safe-area-inset-${side}`);
    }
    if (host) root.dataset.telegramFullscreen = host; else delete root.dataset.telegramFullscreen;
    let lift = document.getElementById('lift-docked-bound');
    if (!lift) { lift = document.createElement('style'); lift.id = 'lift-docked-bound'; document.head.append(lift); }
    lift.textContent = unbound ? 'html[data-layout="docked"] #toast-stack { max-inline-size: none; }' : '';
    const stack = document.getElementById('toast-stack');
    stack?.querySelectorAll('.toast').forEach((toast) => toast.dispose());
    const { showToast } = await import('/static/modules/toast.js');
    for (let i = 0; i < count; i += 1) {
        showToast('A long notice that wraps its words inside the room. '.repeat(count > 1 ? 4 : 2), 'info',
            { ttl: 0, haptic: false, action: { label: 'Retry', run() { window.__retried = (window.__retried || 0) + 1; } } });
    }
    await new Promise((resolve) => setTimeout(resolve, 250));
    const column = document.getElementById('toast-stack');
    column.scrollTop = column.scrollHeight;
    await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
    const box = (el) => el.getBoundingClientRect().toJSON();
    const sidebar = box(document.getElementById('primary-sidebar')), border = box(column);
    const rtl = dir === 'rtl';
    const clear = (r) => (rtl ? sidebar.left - r.right : r.left - sidebar.right);
    const notices = [...column.querySelectorAll('.toast:not(.is-hiding)')].map(box);
    // A press on the sidebar just inside its end, level with the column's middle, reaches the sidebar.
    const x = rtl ? sidebar.left + 2 : sidebar.right - 2, y = (border.top + border.bottom) / 2;
    const at = document.elementFromPoint(x, y);
    return { layout: root.dataset.layout, sidebar: sidebar.width, border, cut: column.hasAttribute('tabindex'),
        scrolled: column.scrollTop, scrollbar: column.offsetWidth - column.clientWidth, column_clear: clear(border),
        notices: notices.map((r) => ({ width: r.width, clear: clear(r) })),
        sidebar_takes_press: Boolean(at?.closest('#primary-sidebar')) };
}"""


# The column read to its end, a finger's tap on the last notice's Retry, then on the × of the notice that is last after
# it: what ran, what is left, and whether each control stood on the screen where it was tapped.
TAPPED = """() => { const column = document.getElementById('toast-stack'); column.scrollTop = column.scrollHeight;
    const notices = [...column.querySelectorAll('.toast:not(.is-hiding)')], last = notices[notices.length - 1];
    // Each notice by its own name, so what a tap removed is known by node, not by count.
    notices.forEach((toast) => { toast.dataset.probe ||= String((window.__probed = (window.__probed || 0) + 1)); });
    return { count: notices.length, ids: notices.map((toast) => toast.dataset.probe), last: last?.dataset.probe,
        retried: window.__retried || 0,
        retry: last?.querySelector('.toast-action')?.getBoundingClientRect().toJSON(),
        close: last?.querySelector('.toast-dismiss')?.getBoundingClientRect().toJSON(), screen: innerHeight }; }"""


def _tap_middle(page, box):
    page.touchscreen.tap(box['x'] + box['width'] / 2, box['y'] + box['height'] / 2)
    page.wait_for_timeout(400)  # past the notice's leaving


def _assert_beside(fact):
    """The bound column and its notices stand clear of the sidebar (a sub-pixel), on the sidebar's side in either
    direction, and the sidebar's own edge takes its press; lifted, the same column crosses it and takes that press."""
    bound, unbound = fact['bound'], fact['unbound']
    assert unbound['column_clear'] < -0.5 and not unbound['sidebar_takes_press'], (
        'the case: unbounded, the column crosses the sidebar', fact)
    assert bound['column_clear'] >= -0.5, ('the column clears the sidebar', fact)
    assert all(notice['clear'] >= -0.5 for notice in bound['notices']), ('every notice clears it', fact)
    assert bound['sidebar_takes_press'], ("the sidebar's edge is its own", fact)


@pytest.mark.parametrize('width,height,touch', [(820, 1180, True), (844, 390, True), (1230, 838, False)],
                         ids=['tablet', 'landscape', 'wide'])
def test_a_docked_page_notice_and_its_column_clear_the_sidebar(toast_ui, tmp_path, width, height, touch):
    """Docked, the page's notice column is the room's (DESIGN "Notices"): with the sidebar dragged wide, neither a
    notice nor the column's border box (its shadow room and, once cut, its scrollbar) reaches over the sidebar, in
    either direction, on Telegram's expanded and fullscreen hosts; a press on the sidebar's edge stays the sidebar's.
    A tablet and a phone held sideways are pressed by a finger: in the cut column Retry runs once and a × closes its
    own notice. In a wide window, by a mouse, the notice keeps its own width."""
    page = _room(toast_ui, width, height, touch=touch)
    name = f'toast-beside-sidebar-{toast_ui["engine"]}-{width}x{height}'
    facts = {'cases': []}
    try:
        page.evaluate(SIDEBAR, '500px')
        for direction in ('ltr', 'rtl'):
            for host in ('', 'expanded', 'active'):
                for count in (1, 8):
                    case = {'dir': direction, 'host': host, 'count': count}
                    facts['cases'].append({**case, 'bound': page.evaluate(BESIDE_SIDEBAR, {**case, 'unbound': False}),
                                           'unbound': page.evaluate(BESIDE_SIDEBAR, {**case, 'unbound': True})})
        page.evaluate(BESIDE_SIDEBAR, {'dir': 'ltr', 'host': '', 'count': 8, 'unbound': False})
        setup_browser.capture(page, name)
        if touch:
            facts['before'] = page.evaluate(TAPPED)
            _tap_middle(page, facts['before']['retry'])
            facts['retried'] = page.evaluate(TAPPED)
            _tap_middle(page, facts['retried']['close'])
            facts['closed'] = page.evaluate(TAPPED)
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()
    for fact in facts['cases']:
        bound, unbound = fact['bound'], fact['unbound']
        assert bound['layout'] == 'docked', fact
        if fact['count'] > 1:
            assert bound['cut'] and bound['scrolled'] > 0, ('the case: a cut column read to its end', fact)
        if width == 1230:
            assert bound['notices'] == unbound['notices'] and bound['border'] == unbound['border'], ('as before', fact)
            assert all(abs(notice['width'] - 420) < 0.5 for notice in bound['notices']), ('its own width', fact)
            continue
        _assert_beside(fact)
    if touch:
        before, retried, closed = facts['before'], facts['retried'], facts['closed']
        assert before['count'] == 8 and before['retry']['bottom'] <= before['screen'], ('the case: Retry on screen', facts)
        gone = lambda earlier, later: [each for each in earlier['ids'] if each != earlier['last']] == later['ids']  # noqa: E731
        assert retried['retried'] == 1 and gone(before, retried), ('a tap on Retry runs it once and its own notice goes', facts)
        assert closed['retried'] == 1 and gone(retried, closed), ('a tap on another × closes that notice alone', facts)


def test_a_docked_column_clears_the_sidebar_at_another_interface_size(toast_ui, tmp_path):
    """At an Interface size other than 100 % (the product's own viewport scale, as a phone or tablet applies it) the
    page is laid out wider than the box a fixed element spans, and a WebKit column keeps a real scrollbar: the bound is
    a share of that box, so the cut column still stands clear of the sidebar and its edge takes the sidebar's press."""
    mobile = {**toast_ui, 'new_page': lambda **options: toast_ui['new_page'](**options, is_mobile=True)}
    page = _room(mobile, 900, 750, touch=True)
    name = f'toast-beside-sidebar-scaled-{toast_ui["engine"]}'
    facts = {}
    try:
        facts['scale'] = page.evaluate('v => window.ouroViewportScale.set(v)', 110)
        page.wait_for_function('() => window.ouroViewportScale.percent === 110')
        page.evaluate(FRAMES)
        page.evaluate(SIDEBAR, '560px')
        case = {'dir': 'ltr', 'host': '', 'count': 8}
        facts['case'] = {**case, 'bound': page.evaluate(BESIDE_SIDEBAR, {**case, 'unbound': False}),
                         'unbound': page.evaluate(BESIDE_SIDEBAR, {**case, 'unbound': True})}
        facts['layout'] = page.evaluate('() => ({ inner: innerWidth, fixed: visualViewport.width })')
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()
    assert facts['scale'] == 'active' and facts['case']['bound']['layout'] == 'docked', facts
    assert facts['case']['bound']['cut'], ('the case: a cut column', facts)
    _assert_beside(facts['case'])


SETUP_NOTICE = """async () => { const { showToast } = await import('/onboarding/static/modules/toast.js');
    showToast('Imported 42 new and replaced 18 translations from your pack into this installation.', 'info',
        { ttl: 0, haptic: false });
    await new Promise((resolve) => setTimeout(resolve, 250));
    const toast = document.querySelector('#toast-stack .toast');
    return { layout: document.documentElement.dataset.layout, sidebar: Boolean(document.getElementById('primary-sidebar')),
        width: toast?.getBoundingClientRect().width }; }"""


@pytest.mark.parametrize('width', [720, 768])
def test_a_docked_page_without_a_sidebar_keeps_its_notices_width(toast_ui, width):
    """First-run setup has no sidebar, though from 720 px its layout is docked: its notices keep their own 420 px; the
    docked bound is the sidebar's (DESIGN "Notices")."""
    page = toast_ui['new_page'](viewport={'width': width, 'height': 900})
    try:
        page.goto(toast_ui['url'] + '/onboarding')
        page.wait_for_function("() => document.documentElement.dataset.layout === 'docked'")
        facts = page.evaluate(SETUP_NOTICE)
    finally:
        page.close()
    assert facts['layout'] == 'docked' and not facts['sidebar'], ('the case: a docked page with no sidebar', facts)
    assert facts['width'] == pytest.approx(420, abs=0.5), ('its own width', facts)


def test_a_dragged_sidebar_leaves_the_docked_notice_beside_it(toast_ui, tmp_path):
    """The sidebar's handle dragged wider and back: once the drag ends the notice and its column stand beside the
    sidebar, and back narrow the notice takes its own width again. While the drag runs the column follows the width the
    drag ends on (panel_widths.js writes it then), which the evidence records."""
    page = _room(toast_ui, 820, 1180)
    name = f'toast-sidebar-drag-{toast_ui["engine"]}'
    facts = {}
    case = {'dir': 'ltr', 'host': '', 'count': 1, 'unbound': False}
    try:
        page.evaluate(SIDEBAR, '280px')
        facts['narrow'] = page.evaluate(BESIDE_SIDEBAR, case)
        handle = page.locator('#primary-sidebar .resize-handle').bounding_box()
        x, y = handle['x'] + handle['width'] / 2, handle['y'] + handle['height'] / 2
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x + 100, y, steps=5)
        page.mouse.move(x + 200, y, steps=5)
        page.evaluate(FRAMES)
        facts['during'] = page.evaluate(BESIDE_SIDEBAR, case)
        page.mouse.up()
        page.evaluate(FRAMES)
        facts['wide'] = page.evaluate(BESIDE_SIDEBAR, case)
        handle = page.locator('#primary-sidebar .resize-handle').bounding_box()
        page.mouse.move(handle['x'] + handle['width'] / 2, y)
        page.mouse.down()
        page.mouse.move(x, y, steps=10)
        page.mouse.up()
        page.evaluate(FRAMES)
        facts['back'] = page.evaluate(BESIDE_SIDEBAR, case)
    finally:
        save_evidence(tmp_path, name, facts)
        print(json.dumps(facts))
        page.close()
    assert facts['wide']['sidebar'] > facts['narrow']['sidebar'] + 150, ('the case: the drag widened the sidebar', facts)
    wide = facts['wide']
    assert wide['column_clear'] >= -0.5 and all(notice['clear'] >= -0.5 for notice in wide['notices']), (
        'the column and its notice clear the sidebar', facts)
    assert wide['sidebar_takes_press'], ("the sidebar's edge is its own", facts)
    assert facts['wide']['notices'][0]['width'] < 420, ('the case: the notice narrowed beside it', facts)
    assert abs(facts['back']['sidebar'] - facts['narrow']['sidebar']) < 4, ('the case: dragged back narrow', facts)
    assert abs(facts['back']['notices'][0]['width'] - 420) < 0.5 and facts['back']['column_clear'] >= -0.5, facts


def test_a_search_covered_by_a_project_holds_no_notice(toast_ui, tmp_path):
    """Main's open search holds the stack below it only while it is what is seen there: a Project laid over Main beside
    it covers the search, and the notice stands at its own corner until the Project closes (toast.js)."""
    page = _room(toast_ui, 1920, 900, saved=history([]))
    name = f'toast-search-covered-{toast_ui["engine"]}'
    facts = {}
    try:
        page.evaluate(SIDEBAR, '520px')
        _notice(page, 'The document is ready.')  # it reaches the search itself; a shorter one stands beside it
        page.evaluate(FRAMES)
        facts['own'] = page.evaluate(PLACED)
        _search(page)
        facts['open'] = page.evaluate(PLACED)
        page.evaluate("p => window.dispatchEvent(new CustomEvent('ouro:open-project', {detail: {project: p}}))", PROJECTS[0])
        page.wait_for_function("() => { const p = document.getElementById('project-panel'); return p.classList.contains('open')"
                               " && !p.getAnimations().some((a) => a.playState === 'running'); }")
        rest(page)
        page.evaluate(FRAMES)
        facts['covered'] = page.evaluate(PLACED)
        setup_browser.capture(page, f'{name}-covered')
        page.keyboard.press('Escape')
        page.wait_for_function("() => document.getElementById('project-panel').hidden")
        rest(page)
        page.evaluate(FRAMES)
        facts['uncovered'] = page.evaluate(PLACED)
        # Again: the Project's room is kept from its first visit, so nothing of it is drawn anew; only the end of its
        # slide says it now lies over Main's search.
        page.evaluate("p => window.dispatchEvent(new CustomEvent('ouro:open-project', {detail: {project: p}}))", PROJECTS[0])
        page.wait_for_function("() => { const p = document.getElementById('project-panel'); return p.classList.contains('open')"
                               " && !p.getAnimations().some((a) => a.playState === 'running'); }")
        rest(page)
        page.evaluate(FRAMES)
        facts['covered_again'] = page.evaluate(PLACED)
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()
    own, covered = facts['own']['stack'], facts['covered']
    assert facts['open']['stack']['top'] >= facts['open']['sheet']['bottom'], ('the case: below the open search', facts)
    assert covered['sheet'] and _crossing(covered['panel'], covered['sheet']), ("the case: Main's search under the Project", facts)
    assert covered['stack']['top'] == pytest.approx(own['top'], abs=0.5), ('a covered sheet holds nothing', facts)
    assert facts['uncovered']['stack']['top'] >= facts['uncovered']['sheet']['bottom'], ('below it again once seen', facts)
    assert facts['covered_again']['stack']['top'] == pytest.approx(own['top'], abs=0.5), ('covered again: nothing held', facts)


# A modal layer pushed and removed through the page's own layer stack (layers.js, as the drawer's owner does) with no
# motion of its own: the room's inert comes and goes and nothing else moves.
STILL_LAYER = {'push': "() => window.__ouroLayers.push({ id: 'still', el: document.getElementById('primary-sidebar'), onClose() {} })",
               'back': "() => window.__ouroLayers.remove('still')"}


@pytest.mark.parametrize('layer', ['drawer', 'still'])
def test_a_notice_that_came_behind_the_drawer_stands_below_the_search_after_back(toast_ui, tmp_path, layer):
    """A notice that arrives while a modal layer makes the room inert stands at its corner, over the phone's drawer
    under the drawer's first row; once Back returns the room, it stands below the room's open search, whose close it
    never covers (toast.js re-reads a layer's inert, the one sign of the room's return where nothing slides)."""
    page = _room(toast_ui, 390, 844, saved=history([]))
    name = f'toast-after-drawer-{layer}-{toast_ui["engine"]}'
    facts = {}
    try:
        facts['own'] = _own_corner(page)
        _search(page)
        if layer == 'drawer':
            page.locator('[data-mobile-nav-toggle]:visible').first.click()
        else:
            page.evaluate(STILL_LAYER['push'])
        page.wait_for_function("(id) => window.__ouroLayers.top() === id && document.querySelector('#page-chat').closest('[inert]')",
                               arg=layer)
        rest(page)
        _notice(page, 'A page notice.')
        page.evaluate(FRAMES)
        facts['drawer'] = page.evaluate(PLACED)
        facts['head'] = page.locator('#primary-sidebar .nav-projects-header').bounding_box()
        if layer == 'drawer':
            page.keyboard.press('Escape')
        else:
            page.evaluate(STILL_LAYER['back'])
        page.wait_for_function("(id) => window.__ouroLayers.top() !== id && !document.querySelector('#page-chat').closest('[inert]')",
                               arg=layer)
        rest(page)
        page.evaluate(FRAMES)
        facts['back'] = page.evaluate(PLACED)
        setup_browser.capture(page, f'{name}-back')
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()
    back = facts['back']
    corner = facts['head']['y'] + facts['head']['height'] + 8 if layer == 'drawer' else facts['own']['stack']['top']
    assert facts['drawer']['stack']['top'] == pytest.approx(corner, abs=1), (
        'the room inert behind the layer: the notice under the bar in front', facts)
    assert back['sheet'], ('the search stays open behind the drawer', facts)
    assert back['stack']['top'] >= back['sheet']['bottom'], ('below the search once the room is back', facts)
    assert back['close']['hit'], ("the search's close takes its press", facts)


# The rows of controls in front (`bars`; `end` is None where none is drawn), the column under them, and every control
# seen in those rows that a press at its centre does not reach because a notice lies there.
UNDER_BARS = """(bars) => {
    const rows = bars.flatMap((bar) => [...document.querySelectorAll(bar)]).filter((el) => el.offsetHeight > 1 && el.getClientRects().length);
    const stack = document.getElementById('toast-stack').getBoundingClientRect();
    const toast = document.querySelector('#toast-stack .toast').getBoundingClientRect();
    const controls = rows.flatMap((row) => [...row.querySelectorAll('button, a[href], input, [role="tab"]')]).filter((el) => {
        const r = el.getBoundingClientRect(); return r.width > 1 && r.height > 1 && !el.closest('[inert]'); });
    return { end: rows.length ? Math.max(...rows.map((row) => row.getBoundingClientRect().bottom)) : null, controls: controls.length,
        step: parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--space-2')),
        stack: { top: stack.top, bottom: stack.bottom }, toast: { top: toast.top, left: toast.left, right: toast.right, bottom: toast.bottom },
        covered: controls.filter((el) => { const r = el.getBoundingClientRect();
            return Boolean(document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2)?.closest('.toast')); })
            .map((el) => el.getAttribute('aria-label') || el.textContent.trim() || el.id) }; }"""
# The × of an open place's window, which stands beside the place's bar: whether a press at its centre reaches it.
CROSS_FREE = """() => { const node = document.querySelector('.place-close'), r = node.getBoundingClientRect();
    return node.contains(document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2)); }"""
# Where the page's column stands while no bar is measured (style.css .toast-stack; no host inset here).
UNMEASURED = 76
DESK, HAND = (1440, 900), (390, 844)


def _serve_notes(page, writes=None):
    """The home folder as the server lists it, its own path the first crumb, with one file; `writes` takes what Save sends."""
    def saved(route):
        writes.append(route.request.post_data_json)
        route.fulfill(json={'path': 'notes.md', 'name': 'notes.md', 'display_path': '/home/notes.md', 'size': 14})

    page.route('**/api/files/list*', lambda route: route.fulfill(json={
        'root_path': '/home', 'path': '.', 'display_path': '/home', 'parent_path': '.', 'breadcrumb': [{'name': '/home', 'path': '.'}],
        'entries': [{'name': 'notes.md', 'path': 'notes.md', 'type': 'file', 'size': 14}]}))
    page.route('**/api/files/read?*', lambda route: route.fulfill(json={
        'path': 'notes.md', 'name': 'notes.md', 'display_path': '/home/notes.md', 'root_path': '/home', 'is_text': True,
        'content': 'Reading notes.', 'size': 14, 'truncated': False}))
    if writes is not None:
        page.route('**/api/files/write', saved)
    # Files read its list as the page loaded, before these answers: it reads it again.
    page.locator('#files-refresh').evaluate('(button) => button.click()')
    page.locator('.files-entry').filter(has_text='notes.md').wait_for(state='attached')
    page.locator('#page-files .files-crumb').wait_for(state='attached')


def _open_notes(page):
    """The served file open for editing in Files, under its folder's crumbs."""
    # By keyboard: on a phone a notice may lie over the first row of the list, which scrolls.
    page.locator('.files-entry').filter(has_text='notes.md').press('Enter')
    page.locator('#files-download').wait_for()
    assert page.locator('#page-files .files-crumb').is_visible()


@pytest.mark.parametrize('reduce', [False, True], ids=['motion', 'reduced'])
@pytest.mark.parametrize('width,height', [DESK, HAND], ids=['desktop', 'phone'])
def test_one_standing_notice_follows_the_bar_in_front_and_covers_none_of_its_controls(toast_ui, tmp_path, width, height, reduce):
    """The owner's correction (25.12): a page notice stood at one height whatever bar was in front. One standing notice
    goes with the owner from Main through the neighbouring places, an open file, a Project and the phone's drawer, and
    stands one step under each one's bar, or under the row of controls below it that it would cover; all of them keep
    their press. With reduced motion too, where no transition's end says that a place came."""
    page = _room(toast_ui, width, height, saved=history([]))
    _serve_notes(page)
    if reduce:
        page.emulate_media(reduced_motion='reduce')
    phone = width < 720
    name = f'toast-under-bars-{toast_ui["engine"]}-{"phone" if phone else "desktop"}{"-reduced" if reduce else ""}'
    facts = {}

    def stands(place, *bars):
        rest(page)
        page.evaluate(FRAMES)
        facts[place] = page.evaluate(UNDER_BARS, list(bars))
        if page.locator('html').get_attribute('data-place-open'):
            facts[place]['cross'] = page.evaluate(CROSS_FREE)
        setup_browser.capture(page, f'{name}-{place}')

    def bar(place):
        return f'#page-{place} > .app-page-header'

    try:
        _notice(page, 'The November conversation is ready to read.', action=True)
        stands('main', bar('chat'))
        if phone:
            open_drawer(page)
            stands('drawer', '#primary-sidebar .nav-projects-header')
            page.keyboard.press('Escape')
            stands('after-drawer', bar('chat'))
        open_project(page)
        stands('project', '#project-panel > .app-page-header')
        page.keyboard.press('Escape')
        page.wait_for_function("() => window.__ouroLayers.top() !== 'project'")
        stands('after-project', bar('chat'))
        # The bar itself grows in place (a host's late inset, a second line): the notice goes with its end.
        main_bar = page.locator('#page-chat > .app-page-header')
        main_bar.evaluate("(bar) => { bar.style.paddingTop = '40px'; }")
        stands('taller', bar('chat'))
        main_bar.evaluate("(bar) => { bar.style.paddingTop = ''; }")
        # A wide window keeps the search of Settings' Skills page over its list. On a phone Settings' search heads its own
        # list right under the bar, and Files' filter lies beside its folder's path.
        under = {'skills': ['#page-settings .skills-search-chrome .ui-search'], 'settings': ['#page-settings .settings-search'],
                 'files': ['.files-band .ui-search'] if phone else []}
        for place in ('dashboard', 'widgets', 'settings', 'skills', 'files'):
            if place == 'skills':  # its rows are pressed in place: on a phone the notice may lie over them
                press_extensions(page, 'extensions/skills')
                extensions_page(page, 'extensions/skills').wait_for(state='visible')
            else:
                open_nav(page, place)
            stands(place, bar('settings' if place == 'skills' else place), *under.get(place, []))
        _open_notes(page)
        # On a phone this notice ends above Save and Download: it stands under the bar, over the folder's path.
        actions = '#page-files .files-preview-actions'
        stands('file', bar('files'), *([] if phone else [actions]))
        facts['file']['actions'] = page.evaluate(UNDER_BARS, [actions])
        if phone:  # over the drawer the notice lies across the middle of Main's card, clear of its picture
            open_nav(page, 'widgets')
            close_place(page)  # the window of a place lies over the room's ☰
            open_drawer(page)
            page.locator('#primary-sidebar .nav-row-main .nav-ouro-ava').click()
            page.locator('#page-chat.active').wait_for()
        else:
            open_nav(page, 'chat')
        stands('back-in-main', bar('chat'))
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()
    for place, seen in facts.items():
        assert seen['end'] is not None, ('the case: every place draws its bar', place, facts)
        # The bars of Dashboard and Widgets hold the place's name alone; the window's × is beside every place's bar.
        assert seen['controls'] or place in ('dashboard', 'widgets'), ('the case: a bar with its controls', place, facts)
        assert ('cross' in seen) == (place in ('dashboard', 'widgets', 'settings', 'skills', 'files', 'file')), (place, facts)
        assert seen.get('cross', True), ('NOTICE_LEAVES_THE_WINDOW_ITS_CROSS', place, facts)
        assert seen['toast']['top'] == pytest.approx(seen['end'] + seen['step'], abs=1.5), ('NOTICE_UNDER_THE_BAR', place, facts)
        assert not seen['covered'], ('NOTICE_LEAVES_THE_BAR_ITS_PRESSES', place, facts)
    assert facts['main']['toast']['top'] < UNMEASURED - 5, ('nearer than the one old height', facts)
    if not phone:
        assert facts['skills']['end'] > facts['settings']['end'] + 1, ("the case: Skills' search stands under its bar", facts)
        assert facts['file']['end'] > facts['files']['end'] + 1, ('the case: an open file adds its own row', facts)
    assert facts['file']['actions']['controls'] and not facts['file']['actions']['covered'], ('NOTICE_LEAVES_A_FILE_ITS_ACTIONS', facts)
    assert facts['taller']['end'] > facts['main']['end'] + 5, ('the case: the bar grew', facts)
    assert facts['back-in-main']['toast']['top'] == pytest.approx(facts['main']['toast']['top'], abs=1), facts


def test_the_answer_to_a_skills_switch_leaves_the_first_card_its_controls(toast_ui, tmp_path):
    """A skill's switch is answered by a short notice, which stands under the search field, over the head of the right column.
    Every read of the page is answered here, so no warning lowers its cards and the first one of each column stands as high as
    it can: its name and its switch keep their presses."""
    page = _room(toast_ui, *DESK, saved=history([]))
    page.route('**/api/extensions', lambda route: route.fulfill(json={'live': {}, 'skills': [
        {'name': name, 'description': 'An installed skill.', 'type': 'instruction', 'enabled': on, 'review_status': 'clean',
         'review_gate': {'executable_review': True}} for name, on in (('spare_skill', True), ('gate_skill', False))]}))
    page.route('**/api/state', lambda route: route.fulfill(json={
        'sha': '', 'supervisor_ready': True, 'active_chat_activities': [], 'projects': [], 'project_chat_ids': [],
        'github_token_configured': False}))
    page.route('**/api/skills/lifecycle-queue*', lambda route: route.fulfill(json={'events': []}))
    name, facts, card = f'toast-over-skills-{toast_ui["engine"]}', {}, '#page-settings .skills-installed-card'
    try:
        with page.expect_response('**/api/skills/lifecycle-queue*'):
            open_extensions(page, 'extensions/skills')
        page.locator(card).first.wait_for()
        page.wait_for_function("(selector) => document.querySelectorAll(selector).length === 2", arg=card)
        _notice(page, 'gate_skill is off')
        rest(page)
        page.evaluate(FRAMES)
        facts['search'] = page.evaluate(UNDER_BARS, ['#page-settings .skills-search-chrome .ui-search'])
        facts['card'] = page.evaluate(UNDER_BARS, [card])
        facts['warning'] = (page.locator('#skills-status').text_content() or '').strip()
        setup_browser.capture(page, name)
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()
    search = facts['search']
    assert not facts['warning'], ('the case: every read was answered', facts)
    assert facts['card']['controls'] and not facts['card']['covered'], ('NOTICE_LEAVES_THE_FIRST_SKILL_ITS_CONTROLS', facts)
    assert search['toast']['top'] == pytest.approx(search['end'] + search['step'], abs=1.5), ('NOTICE_UNDER_THE_SEARCH', facts)


def test_a_surface_ending_just_under_the_bar_lowers_the_notice_and_gives_its_place_back(toast_ui, tmp_path):
    """What ends between the notice's own place and the one it used to stand at counts: the column is measured where the
    bar ends, steps below such a surface, and stands under the bar again once the surface has gone."""
    page = _room(toast_ui, *DESK, saved=history([]))
    name, facts = f'toast-low-surface-{toast_ui["engine"]}', {}
    try:
        _notice(page, 'The November conversation is ready to read.', action=True)
        rest(page)
        facts['corner'] = _bar_corner(page)
        facts['own'] = page.locator(STACK).bounding_box()
        facts['surface'] = page.evaluate("""async (corner) => {
            const { noticesBelow } = await import('/static/modules/toast.js');
            const strip = document.createElement('div');
            Object.assign(strip.style, { position: 'absolute', zIndex: 5, top: `${corner - 6}px`, height: '14px', right: 0, width: '420px' });
            document.getElementById('page-chat').append(strip);
            window.__strip = strip;
            noticesBelow(strip, { flow: true });
            return strip.getBoundingClientRect().toJSON();
        }""", facts['corner'])
        rest(page)
        page.evaluate(FRAMES)
        facts['below'] = page.locator(STACK).bounding_box()
        page.evaluate("() => { window.__strip.style.display = 'none'; }")
        page.evaluate(FRAMES)
        facts['back'] = page.locator(STACK).bounding_box()
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()
    assert facts['corner'] < facts['surface']['bottom'] < UNMEASURED, ('the case: it ends short of the old place', facts)
    assert facts['own']['y'] == pytest.approx(facts['corner'], abs=1), ('NOTICE_UNDER_THE_BAR', facts)
    assert facts['below']['y'] == pytest.approx(facts['surface']['bottom'] + 8, abs=1.5), ('NOTICE_BELOW_A_LOW_SURFACE', facts)
    assert facts['back']['y'] == pytest.approx(facts['corner'], abs=1), ('NOTICE_RETURNS_UNDER_THE_BAR', facts)


@pytest.mark.parametrize('tall', [False, True], ids=['words', 'tall'])
@pytest.mark.parametrize('width,height', [DESK, HAND], ids=['desktop', 'phone'])
def test_an_open_files_save_takes_its_press_under_a_standing_notice(toast_ui, tmp_path, width, height, tall):
    """Save and Download head an open file under the page's bar and its folder's path. A kept notice that would reach them
    stands below them and goes with them when the file's name takes another line; on a phone a short one ends above them
    and stands under the bar, over the path."""
    page = _room(toast_ui, width, height, saved=history([]))
    phone, writes, facts = width < 720, [], {}
    name = f'toast-file-save-{toast_ui["engine"]}-{"phone" if phone else "desktop"}-{"tall" if tall else "words"}'
    _serve_notes(page, writes)

    def read(case):
        page.evaluate(FRAMES)
        facts[case] = {'actions': page.evaluate(UNDER_BARS, ['#page-files .files-preview-actions']),
                       'bars': page.evaluate(UNDER_BARS, ['#page-files > .app-page-header'])}
        setup_browser.capture(page, f'{name}-{case}')

    try:
        _notice(page, 'The November conversation is ready to read.' + (
            ' It holds the notes about the harbour, the tide tables and the photographs from the autumn walk along the shore.'
            ' The pictures of the lighthouse lie in a folder of their own.' if tall else ''),
            action=tall)
        open_nav(page, 'files')
        _open_notes(page)
        rest(page)
        read('file')
        # A name that takes more lines moves the actions on a phone without resizing them.
        page.locator('.files-preview-path').evaluate("(el) => { el.textContent = '/home/a long folder name/'.repeat(8); }")
        read('longer-name')
        page.locator('.files-editor').press_sequentially('x')
        assert page.locator(f'{STACK} .toast').is_visible()
        page.locator('#files-save').click()
        page.locator('#files-preview-status').filter(has_text='Saved.').wait_for()
        assert len(writes) == 1 and 'x' in writes[0]['content'], writes
        assert page.locator(f'{STACK} .toast').is_visible()
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()
    for case, seen in facts.items():
        row = seen['bars' if phone and not tall else 'actions']
        assert row['toast']['top'] == pytest.approx(row['end'] + row['step'], abs=1.5), ('NOTICE_CLEAR_OF_THE_ACTIONS', case, facts)
        assert not seen['bars']['covered'] and not seen['actions']['covered'], (case, facts)
    moved = facts['longer-name']['actions']['end'] - facts['file']['actions']['end']
    assert moved > 5 if phone else abs(moved) <= 1, ('the case: the name moved the actions on a phone', facts)


# The column's last notice closed: where it stood, then frame by frame until it has gone, with the column's top and, of the
# notices that stay, the first one's place in the window's layout (its glide's own transform left out).
CLOSE_LAST = """async () => { const stack = document.getElementById('toast-stack'), all = [...stack.querySelectorAll('.toast')];
    const leaving = all.at(-1), stays = all.length > 1 ? all[0] : null;
    const look = () => { const r = leaving.getBoundingClientRect(), s = stack.getBoundingClientRect();
        return { left: r.left, top: r.top, width: r.width, shown: r.left >= s.left && r.right <= s.right, column: s.top,
            stays: stays && s.top + stays.offsetTop }; };
    const frames = [look()];
    leaving.querySelector('.toast-dismiss').click();
    while (leaving.isConnected && frames.length < 60) { frames.push(look()); await new Promise((r) => requestAnimationFrame(r)); }
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    return { frames, after: stays && stays.getBoundingClientRect().top, gone: !leaving.isConnected }; }"""


def test_of_two_notices_the_one_left_takes_its_place_at_once_and_the_last_fades_where_it_stood(toast_ui, tmp_path):
    """Two notices reach an open file's Save, so they stand below its row. One closed, the other fits above that row: its
    place is under the bar from the press on, not after the closed one has faded. Closed last, it fades where it stood."""
    page = _room(toast_ui, 1120, 800, saved=history([]))
    _serve_notes(page)
    name, facts = f'toast-one-of-two-{toast_ui["engine"]}', {}
    try:
        open_nav(page, 'files')
        page.locator('.files-entry').filter(has_text='notes.md').press('Enter')
        page.locator('#files-download').wait_for()
        # The row stands low enough for one notice above it and not for two, as under a long folder's path, and within
        # the room the column keeps for that one's shadow, where a closed notice still counted holds the other down.
        page.locator('#page-files .files-preview-actions').evaluate("(row) => { row.style.marginTop = '50px'; }")
        _notice(page, 'The document is ready.', action=True)
        rest(page)
        page.evaluate(FRAMES)
        facts['alone'] = page.evaluate(UNDER_BARS, ['#page-files > .app-page-header'])
        _notice(page, 'The November conversation is ready to read, and so are its pictures.', action=True)
        rest(page)
        page.evaluate(FRAMES)
        facts['two'] = page.evaluate(UNDER_BARS, ['#page-files .files-preview-actions'])
        setup_browser.capture(page, f'{name}-two')
        facts['first'] = page.evaluate(CLOSE_LAST)
        rest(page)
        setup_browser.capture(page, f'{name}-one')
        facts['last'] = page.evaluate(CLOSE_LAST)
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()
    own = facts['alone']['end'] + facts['alone']['step']
    assert facts['alone']['toast']['top'] == pytest.approx(own, abs=1.5), ('the case: one fits above the row', facts)
    assert facts['two']['toast']['top'] == pytest.approx(facts['two']['end'] + facts['two']['step'], abs=1.5), ('the case: two do not', facts)
    first, last = facts['first'], facts['last']
    assert first['gone'] and last['gone'] and len(first['frames']) > 3 and len(last['frames']) > 3, facts
    for frame in first['frames'][1:]:
        assert frame['stays'] == pytest.approx(own, abs=1.5), ('NOTICE_LEFT_TAKES_ITS_PLACE_AT_ONCE', frame, facts)
    for kind, seen in (('one of two', first), ('last', last)):
        for frame in seen['frames'][1:]:
            # The fade itself sinks 8 px (style.css toast-out).
            assert frame['left'] == pytest.approx(seen['frames'][0]['left'], abs=1) \
                and -1 <= frame['top'] - seen['frames'][0]['top'] <= 9, ('NOTICE_FADES_WHERE_IT_STOOD', kind, frame, facts)
    assert all(frame['shown'] for frame in last['frames']), ('NOTICE_FADES_WHERE_IT_STOOD', facts)


# The filter over a folder's files and what a press takes at its end by the notices, with the column as it stands there.
FILTER = """() => { const field = document.querySelector('#page-files .ui-search'), row = field.getBoundingClientRect();
    const stack = document.getElementById('toast-stack'), s = stack.getBoundingClientRect(), t = stack.querySelector('.toast').getBoundingClientRect();
    const hit = document.elementFromPoint(row.right - 6, row.top + row.height / 2);
    return { row: { left: row.left, right: row.right, top: row.top, bottom: row.bottom }, cut: stack.hasAttribute('tabindex'),
        column: { left: s.left, top: s.top, bottom: s.bottom }, toast: { left: t.left, top: t.top, bottom: t.bottom },
        held: stack.hasAttribute('data-held'), takes: field.contains(hit) }; }"""


def test_a_notice_goes_round_only_what_it_would_cover_itself(toast_ui, tmp_path):
    """Beside Files' filter the notice ends clear of it and stands under the bar: the empty room of its shadow takes no
    press and covers nothing. Its words cut, the column scrolls and takes every press over it: all of it clears the filter."""
    page = _room(toast_ui, 1120, 800, saved=history([]))
    _serve_notes(page)
    name, facts = f'toast-beside-filter-{toast_ui["engine"]}', {}
    try:
        open_nav(page, 'files')
        _notice(page, LONG_NEWS)
        rest(page)
        page.evaluate(FRAMES)
        facts['corner'] = page.evaluate(UNDER_BARS, ['#page-files > .app-page-header'])
        facts['whole'] = page.evaluate(FILTER)
        setup_browser.capture(page, name)
        page.set_viewport_size({'width': 1120, 'height': int(facts['whole']['toast']['bottom']) + 10})
        rest(page)
        page.evaluate(FRAMES)
        facts['cut'] = page.evaluate(FILTER)
        setup_browser.capture(page, f'{name}-cut')
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()
    whole, cut = facts['whole'], facts['cut']
    assert whole['column']['left'] < whole['row']['right'] < whole['toast']['left'], ('the case: only the shadow reaches it', facts)
    assert whole['toast']['top'] == pytest.approx(facts['corner']['end'] + facts['corner']['step'], abs=1.5), ('NOTICE_STAYS_BESIDE_THE_FILTER', facts)
    assert whole['toast']['top'] < whole['row']['bottom'] and whole['toast']['bottom'] > whole['row']['top'], ('the case: side by side', facts)
    assert not whole['cut'] and whole['takes'], facts
    assert cut['cut'] and not cut['held'] and cut['column']['left'] < cut['row']['right'], ('the case: a scrolling column in sight reaches it', facts)
    assert cut['takes'] and cut['column']['top'] >= cut['row']['bottom'], ('SCROLLING_COLUMN_CLEARS_THE_FILTER', facts)


# A timed notice whose own time is told by its length, so each start of it is counted.
OWN_TIME = """() => { const set = window.setTimeout.bind(window); window.__started = 0;
    window.setTimeout = (fn, ms, ...rest) => { if (ms === 77777) window.__started += 1; return set(fn, ms, ...rest); }; }"""
STANDS = """() => { const stack = document.getElementById('toast-stack'), kept = stack.querySelector('.toast:not(:has(.toast-action))');
    return { ...window.__churn, held: stack.hasAttribute('data-held'), started: window.__started,
        top: kept && stack.getBoundingClientRect().top + kept.offsetTop, notices: stack.querySelectorAll('.toast:not(.is-hiding)').length }; }"""


@pytest.mark.parametrize('height', [380, 280], ids=['cut', 'no-room'])
def test_an_update_with_no_room_beside_a_standing_notice_is_tried_once(toast_ui, tmp_path, height):
    """A low phone with a file open: a short notice fits above Save and Download, an update's beside it does not, nor do
    both below that row. The update is tried once and waits: the first notice keeps its place and its time, and the next
    try comes with a change of the window or of the notices."""
    page = _room(toast_ui, HAND[0], height, f'({OWN_TIME})()', saved=history([]))
    _serve_notes(page)
    name, facts = f'toast-update-tried-once-{toast_ui["engine"]}-{height}', {}
    arrival = page.locator(f'{STACK} .toast:not(.is-hiding)', has_text='An update to Ouroboros is available')

    def offer(sha):
        page.evaluate("([sha]) => window.__testAnnounce.sync(sha, { channel: 'development' })", [sha * 40])

    try:
        page.evaluate("""async () => { const { createUpdateAnnouncement } = await import('/static/modules/update_announcement.js');
            window.__testAnnounce = createUpdateAnnouncement({ openUpdates() {} }); }""")
        open_nav(page, 'files')
        _open_notes(page)
        page.evaluate("""async () => { const { showToast } = await import('/static/modules/toast.js');
            showToast('The document is ready.', 'info', { ttl: 77777, haptic: false }); }""")
        rest(page)
        page.evaluate(FRAMES)
        page.evaluate(CHURN_WATCH)
        facts['before'] = page.evaluate(STANDS)
        offer('a')
        page.wait_for_function('() => window.__churn.added > 0')
        page.wait_for_timeout(500)
        facts['waiting'] = page.evaluate(STANDS)
        setup_browser.capture(page, name)
        # A window as short, a little narrower: one try, no more.
        page.set_viewport_size({'width': HAND[0] - 10, 'height': height})
        page.wait_for_timeout(400)
        facts['narrower'] = page.evaluate(STANDS)
        page.set_viewport_size({'width': HAND[0], 'height': HAND[1]})
        arrival.wait_for()
        rest(page)
        facts['tall'] = page.evaluate(STANDS)
        # The neighbour gone, its place is the update's.
        arrival.locator('.toast-dismiss').click()
        arrival.wait_for(state='detached')
        page.set_viewport_size({'width': HAND[0], 'height': height})
        rest(page)
        offer('b')
        page.wait_for_timeout(300)
        facts['again'] = page.evaluate(STANDS)
        page.locator(f'{STACK} .toast-dismiss').click()
        page.wait_for_timeout(500)
        facts['neighbour-gone'] = {**page.evaluate(STANDS), 'shown': arrival.count()}
        page.evaluate('() => window.__testAnnounce.dispose()')
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()
    before, waiting, narrower = facts['before'], facts['waiting'], facts['narrower']
    assert waiting['added'] == 1 and waiting['opportunities'] == 0, ('UPDATE_TRIED_ONCE', facts)
    assert narrower['added'] <= 2 and narrower['opportunities'] <= 1, ('UPDATE_TRIED_ONCE_PER_CHANGE', facts)
    for seen in (waiting, narrower):
        assert seen['top'] == pytest.approx(before['top'], abs=1) and not seen['held'], ('NOTICE_KEEPS_ITS_PLACE', facts)
        assert seen['started'] == before['started'] == 1, ('NOTICE_KEEPS_ITS_TIME', facts)
    assert facts['tall']['notices'] == 2, ('UPDATE_SHOWN_IN_A_TALLER_WINDOW', facts)
    assert facts['again']['notices'] == 1 and facts['neighbour-gone']['shown'] == 1, ('UPDATE_SHOWN_IN_THE_FREED_PLACE', facts)


def test_an_update_takes_the_place_a_long_notice_left(toast_ui, tmp_path):
    """A low phone with a file open: a long notice goes under Save and Download, and the update beside it has to wait. That
    notice closed, the update fits over the row by itself and comes at once, with no change of the window."""
    page = _room(toast_ui, HAND[0], 350, saved=history([]))
    _serve_notes(page)
    name, facts, actions = f'toast-update-after-long-{toast_ui["engine"]}', {}, '#page-files .files-preview-actions'
    arrival = page.locator(f'{STACK} .toast:not(.is-hiding)', has_text='An update to Ouroboros is available')
    try:
        page.evaluate("""async () => { const { createUpdateAnnouncement } = await import('/static/modules/update_announcement.js');
            window.__testAnnounce = createUpdateAnnouncement({ openUpdates() {} }); }""")
        open_nav(page, 'files')
        _open_notes(page)
        _notice(page, 'The November conversation came over with every file it had. ' * 5)
        rest(page)
        facts['long'] = page.evaluate(UNDER_BARS, [actions])
        # The offer is tried once its saved record has been read. That try has to come, and find no room, before the × is pressed.
        page.evaluate("""() => { new MutationObserver((rows) => { window.__offerTried ||= rows.some((row) => [...row.addedNodes]
            .some((node) => /an update to ouroboros/i.test(node.textContent))); })
            .observe(document.getElementById('toast-stack'), { childList: true }); }""")
        page.evaluate("() => window.__testAnnounce.sync('c'.repeat(40), { channel: 'development' })")
        page.wait_for_function('() => window.__offerTried')
        rest(page)
        facts['waiting'] = arrival.count()
        page.locator(f'{STACK} .toast-dismiss').click()
        arrival.wait_for()
        rest(page)
        facts['by-itself'] = page.evaluate(UNDER_BARS, [actions])
        setup_browser.capture(page, name)
        page.evaluate('() => window.__testAnnounce.dispose()')
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()
    long, alone = facts['long'], facts['by-itself']
    assert long['toast']['top'] >= long['end'] and facts['waiting'] == 0, ('the case: under the row, with no room beside it', facts)
    assert alone['toast']['bottom'] <= alone['end'] and not alone['covered'], ('UPDATE_OVER_THE_ROW_BY_ITSELF', facts)


def test_a_refused_pin_is_said_in_the_drawer_beside_the_controls_it_leaves_free(toast_ui, tmp_path):
    """A Pin of the first Project the host refused is said at once over the open drawer. While it shows, a mouse still
    reaches Find a project, +, the same row's Pin (a second request goes out) and the notice's own ×."""
    page = _room(toast_ui, *HAND, saved=history([]), touch=False)
    writes = []

    def refuse(route):
        writes.append(route.request.post_data_json)
        route.fulfill(status=503, json={'error': 'Synthetic write outage'})

    page.route('**/api/projects/gate-0/update', refuse)
    failures = page.locator(f'{STACK} .toast:not(.is-hiding)').filter(has_text='Could not save project pin')
    first = page.locator('.nav-project-item[data-nav-project-id="gate-0"]')
    name = f'toast-pin-refused-{toast_ui["engine"]}'
    try:
        open_drawer(page)
        rest(page)
        first.locator('.nav-project-row').hover()
        first.locator('.nav-project-pin').click()
        failures.first.wait_for()
        rest(page)
        setup_browser.capture(page, name)
        page.locator('.nav-find-input').click()
        assert page.evaluate("document.activeElement.matches('.nav-find-input')") and failures.count() == 1
        first.locator('.nav-project-row').hover()
        first.locator('.nav-project-pin').click()
        page.wait_for_function("() => document.querySelectorAll('#toast-stack .toast:not(.is-hiding)').length === 2")
        assert writes == [{'pinned': True}] * 2, writes
        page.locator('#nav-projects-add').click()
        page.locator('[data-np-name]').wait_for()
        page.keyboard.press('Escape')
        page.locator('[data-np-name]').wait_for(state='detached')
        for left in (1, 0):
            failures.first.locator('.toast-dismiss').click()
            page.wait_for_function("(n) => document.querySelectorAll('#toast-stack .toast:not(.is-hiding)').length === n", arg=left)
    finally:
        page.close()


# The drawer's column and its first row, with the column's one notice where it shows.
READ_ON = """() => {
    const side = document.getElementById('primary-sidebar'), row = side.querySelector('.nav-projects-header').getBoundingClientRect();
    const toast = document.querySelector('#toast-stack .toast:not(.is-hiding)')?.getBoundingClientRect();
    return { scrolled: side.scrollTop, head: getComputedStyle(side.querySelector('.sidebar-head')).position, row: row.bottom,
        screen: { width: visualViewport.width, height: visualViewport.height },
        toast: toast ? { top: toast.top, left: toast.left, right: toast.right, bottom: toast.bottom } : null }; }"""


def test_a_refused_pin_far_down_a_low_drawer_stands_whole_on_the_screen(toast_ui, tmp_path):
    """In a window too low for the drawer's head and one Project the head goes with the list. A Pin refused far down that
    list is still said whole on the screen, a step under where the drawer's first row stands before any scroll, and its
    × takes the press."""
    page = _room(toast_ui, *HAND, saved=history([]), touch=False)
    page.route('**/api/projects/gate-12/update',
               lambda route: route.fulfill(status=503, json={'error': 'Synthetic write outage'}))
    failure = page.locator(f'{STACK} .toast:not(.is-hiding)').filter(has_text='Could not save project pin')
    project = page.locator('.nav-project-item[data-nav-project-id="gate-12"]')
    name, facts = f'toast-low-drawer-{toast_ui["engine"]}', {}
    try:
        open_drawer(page)
        rest(page)
        page.set_viewport_size({'width': HAND[0], 'height': int(page.evaluate(NEED)) - 8})
        page.wait_for_function(CROWD)
        rest(page)
        page.evaluate("() => { document.getElementById('primary-sidebar').scrollTop = 0; }")
        facts['start'] = page.evaluate(READ_ON)
        project.locator('.nav-project-row').hover()
        project.locator('.nav-project-pin').click()
        failure.wait_for()
        rest(page)
        page.evaluate(FRAMES)
        facts['crowd'] = page.evaluate(CROWD)
        facts['said'] = page.evaluate(READ_ON)
        setup_browser.capture(page, name)
        failure.locator('.toast-dismiss').click()
        failure.wait_for(state='detached')
    finally:
        save_evidence(tmp_path, name, facts)
        page.close()
    start, said = facts['start'], facts['said']
    assert facts['crowd'] and said['head'] == 'static', ('the case: the head goes with the list', facts)
    assert start['scrolled'] == 0 and said['scrolled'] > 0 and said['row'] < 0, ('the case: the first row is read past', facts)
    assert said['toast']['top'] == pytest.approx(start['row'] + 8, abs=1.5), ('NOTICE_KEEPS_ITS_PLACE', facts)
    assert said['toast']['top'] >= 0 and said['toast']['bottom'] <= said['screen']['height'], ('NOTICE_WHOLE_ON_SCREEN', facts)
    assert said['toast']['left'] >= 0 and said['toast']['right'] <= said['screen']['width'], ('NOTICE_WHOLE_ON_SCREEN', facts)
