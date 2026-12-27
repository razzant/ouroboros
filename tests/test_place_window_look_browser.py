"""How the window of an open place lies over the app (web/style.css, web/modules/drawer_drag.js, web/modules/toast.js;
docs/DESIGN.md "Shell"): its box and its veil, one quiet row at its head, the notices inside it, and on a phone a sheet
that a finger pulls down. What it leaves of the room is tests/test_place_window_browser.py's."""
from __future__ import annotations

import pytest

from tests._phone_touch import touch
from tests.test_design_system_gate_browser import seed_page
from tests.test_place_window_browser import CLOSED, DESK, PHONE, ROOMS, enter, press_icon, rows, subscription_ui
from tests.test_shell_interactions_browser import CALL_MARK, _route_call_mark_assets, boot, evidence, shell_ui

pytestmark = [pytest.mark.ui_browser]
__all__ = ['shell_ui', 'subscription_ui']

LOOK = """() => {
    const box = (node) => { const b = node.getBoundingClientRect(); return {left: b.left, top: b.top, right: b.right, bottom: b.bottom, middle: b.top + b.height / 2}; };
    const page = document.querySelector('.page.active'), head = page.querySelector('.app-page-header'), cross = document.querySelector('.place-close');
    const controls = [...head.querySelectorAll('button, input, h2, .app-page-lead-title')].filter((node) => {
        const b = node.getBoundingClientRect(); return b.width > 2 && b.height > 2 && !node.closest('.app-tab-strip, .files-crumb') && !node.matches('#files-hidden, [type="search"]'); });
    const [app, icon, veil] = ['#app', '.nav-rail [data-nav-page="files"]', '.place-scrim'].map((what) => document.querySelector(what));
    const at = box(icon), over = document.elementFromPoint((at.left + at.right) / 2, at.middle);
    const style = getComputedStyle(veil);
    return {app: box(app), window: box(document.getElementById('place-window')), head: box(head), cross: getComputedStyle(cross).display === 'none' ? null : box(cross),
        row: controls.map((node) => ({name: node.id || node.className, ...box(node)})), veil: box(veil), blur: style.backdropFilter || style.webkitBackdropFilter,
        icon: over === veil, sideways: document.scrollingElement.scrollWidth - innerWidth};
}"""
TOAST = """async () => {
    const {showToast} = await import('/static/modules/toast.js');
    showToast('A notice of the open place', 'info');
    await new Promise((done) => setTimeout(done, 400));
    const toast = document.querySelector('#toast-stack .toast'), close = toast.querySelector('.toast-dismiss'), b = toast.getBoundingClientRect(), c = close.getBoundingClientRect();
    const hit = document.elementFromPoint(c.left + c.width / 2, c.top + c.height / 2);
    return {left: b.left, top: b.top, right: b.right, pressed: close.contains(hit)};
}"""


# Its fullscreen with a status bar and its own row, on the shared stand-in; a client without a Back of its own.
TELEGRAM = """(back) => { const app = window.Telegram.WebApp; app.isFullscreen = true; app.safeAreaInset.top = 47;
    app.contentSafeAreaInset.top = 46; if (!back) delete app.BackButton; }"""


def one_row(seen):
    """The head's controls and the window's × stand on one line and never on one another."""
    items = sorted([*seen['row'], *([seen['cross']] if seen['cross'] else [])], key=lambda item: item['left'])
    assert all(abs(item['middle'] - items[0]['middle']) <= 1.5 for item in items), seen
    assert all(left['right'] <= right['left'] + 1 for left, right in zip(items, items[1:])), seen


@pytest.mark.parametrize('rtl', [False, True], ids=['ltr', 'rtl'])
def test_a_place_is_one_window_over_the_whole_app(shell_ui, tmp_path, rtl):
    facts = {}
    for width, height in (DESK, (1726, 1093), (960, 600), (844, 390)):  # the last but one is 1440 x 900 at 150 per cent
        page = seed_page(shell_ui, width, height)
        try:
            boot(page, shell_ui)
            if rtl:
                page.evaluate("document.documentElement.dir = 'rtl'")
            for place in ('settings', 'dashboard', 'files', 'circles', 'widgets'):
                press_icon(page, DESK, place)
                facts[f'{width}-{place}'] = page.evaluate(LOOK)
                if place == 'dashboard':
                    facts[f'{width}-toast'] = page.evaluate(TOAST)
                page.locator('.place-close').click()
                page.wait_for_function(CLOSED)
        finally:
            evidence(tmp_path, f'place-look-{"rtl" if rtl else "ltr"}-{shell_ui["engine"]}', facts)
            page.close()
    for name, seen in facts.items():
        size, _, place = name.partition('-')
        if place == 'toast':
            window, head = facts[f'{size}-dashboard']['window'], facts[f'{size}-dashboard']['head']
            assert head['bottom'] <= seen['top'] and window['left'] < seen['left'] and seen['right'] < window['right'], (name, seen, window)
            assert seen['pressed'], ('a notice stands above the veil and is pressed there', name)
            continue
        app, window = seen['app'], seen['window']
        width, height = app['right'] - app['left'], app['bottom'] - app['top']
        assert abs((window['left'] + window['right']) - (app['left'] + app['right'])) <= 1.5, (name, 'in the middle', seen)
        assert abs((window['top'] + window['bottom']) - (app['top'] + app['bottom'])) <= 1.5, (name, 'in the middle', seen)
        assert abs(window['right'] - window['left'] - min(1408 if place == 'widgets' else 1104, width - 152)) <= 1, (name, seen)
        assert abs(window['bottom'] - window['top'] - (height - 2 * max(min(48, height * .08), (height - 900) / 2))) <= 1, (name, seen)
        assert (seen['veil']['left'], seen['veil']['top'], seen['veil']['right']) == (0, 0, int(size)) and seen['icon'], (name, 'the icons lie under it too', seen)
        assert seen['blur'] == 'blur(5px)' and seen['sideways'] <= 0, (name, seen)
        assert abs(seen['cross']['middle'] - window['top'] - 29) <= 1 and seen['head']['bottom'] - window['top'] >= 57, (name, seen)
        one_row(seen)


@pytest.mark.parametrize('way', ['phone', 'telegram', 'telegram without Back'])
def test_a_sheet_stands_under_a_strip_of_the_room_with_one_way_out_drawn(shell_ui, tmp_path, way):
    page = seed_page(shell_ui, *PHONE, telegram=way != 'phone')
    if way != 'phone':
        page.add_init_script(f"({TELEGRAM})({str(way == 'telegram').lower()})")
    inset = 0 if way == 'phone' else 47 + 46
    facts = {}
    try:
        boot(page, shell_ui)
        for place in ('settings', 'files', 'circles'):
            press_icon(page, PHONE, place)
            while page.evaluate('window.__ouroLayers.top()') != 'place':
                page.evaluate('history.back()')
                page.wait_for_timeout(200)
            facts[place] = page.evaluate(LOOK)
            page.evaluate("window.__ouroLayers.back('host-back')")
            page.wait_for_function(CLOSED)
            page.wait_for_timeout(200)
    finally:
        evidence(tmp_path, f'place-sheet-{way.replace(" ", "-")}-{shell_ui["engine"]}', facts)
        page.close()
    for place, seen in facts.items():
        window = seen['window']
        assert [round(window[side]) for side in ('left', 'top', 'right', 'bottom')] == [0, inset + 52, PHONE[0], PHONE[1]], (place, inset, seen)
        assert bool(seen['cross']) == (way != 'telegram'), ('Telegram draws the one Back while it works', place, seen)
        if seen['cross']:
            assert [round(seen['cross']['top'] - window['top']), round(PHONE[0] - seen['cross']['right'])] == [7, 12], (place, seen)
        if place != 'files':  # its actions scroll sideways in the row
            one_row(seen)


@pytest.mark.parametrize('over', ROOMS)
def test_a_finger_pulls_the_sheet_down_and_never_the_list_out(shell_ui, tmp_path, over):
    if shell_ui['engine'] != 'chromium':
        pytest.skip('CDP Input.dispatchTouchEvent requires Chromium')
    page = seed_page(shell_ui, *PHONE)
    rows(page)
    facts = {}
    state = """() => ({place: document.documentElement.dataset.placeOpen || '', drawer: document.body.classList.contains('nav-drawer-open'),
        project: document.body.classList.contains('project-panel-open'), top: Math.round(document.getElementById('place-window').getBoundingClientRect().top)})"""
    try:
        room = enter(page, shell_ui, PHONE, over)
        press_icon(page, PHONE, 'circles', room)
        for name, start, by in (('sideways', (60, 400), (260, 0)), ('sideways on the strip', (60, 20), (260, 0)), ('a short pull', (180, 80), (0, 90))):
            touch(page, *start, 400, by)
            page.wait_for_timeout(500)
            facts[name] = page.evaluate(state)
        touch(page, 180, 80, 300, (0, 420))
        page.wait_for_function(CLOSED)
        page.wait_for_timeout(300)
        facts['closed'] = page.evaluate(state)
    finally:
        evidence(tmp_path, f'place-sheet-pull-{over}', facts)
        page.close()
    for name in ('sideways', 'sideways on the strip', 'a short pull'):
        assert facts[name] == {'place': 'circles', 'drawer': False, 'project': over == 'project', 'top': 52}, (name, facts)
    assert (facts['closed']['place'], facts['closed']['drawer'], facts['closed']['project']) == ('', False, over == 'project'), facts


def test_the_name_of_files_pulls_its_sheet_down_too(shell_ui, tmp_path):
    if shell_ui['engine'] != 'chromium':
        pytest.skip('CDP Input.dispatchTouchEvent requires Chromium')
    page = seed_page(shell_ui, *PHONE)
    try:
        boot(page, shell_ui)
        press_icon(page, PHONE, 'files')
        at = page.evaluate('''() => { const head = document.querySelector('#page-files > .app-page-header').getBoundingClientRect();
            for (let x = 20; x < 220; x += 4) { const y = head.top + head.height / 2, hit = document.elementFromPoint(x, y);
                if (!hit.closest('button, input, label')) return [x, y]; } }''')
        assert at, 'the head shows a part that is no control'
        touch(page, *at, 300, (0, 420))
        page.wait_for_function(CLOSED)
    finally:
        evidence(tmp_path, 'place-sheet-pull-files', {})
        page.close()


@pytest.mark.parametrize('size,way', [(DESK, ''), ((960, 600), ''), ((1726, 1093), ''), (PHONE, ''), (PHONE, 'telegram')],
                         ids=['desk', '150 per cent', 'large', 'phone', 'telegram'])
def test_the_mark_of_a_running_call_stands_in_the_free_strip_above_the_window(shell_ui, tmp_path, size, way):
    page = seed_page(shell_ui, *size, telegram=bool(way))
    if way:
        page.add_init_script(f'({TELEGRAM})(true)')
    facts, row = {}, 47 + 46 if way else 0
    probe = '''() => { const box = (what) => { const b = document.querySelector(what).getBoundingClientRect(); return [b.left, b.top, b.right, b.bottom]; };
        return {mark: box('.call-mark'), end: box('.call-mark-end'), window: box('#place-window'), list: document.documentElement.style.getPropertyValue('--call-mark-height')}; }'''
    try:
        _route_call_mark_assets(page)
        boot(page, shell_ui)
        page.evaluate(CALL_MARK)
        facts['room'] = page.evaluate(probe)
        press_icon(page, size, 'files')
        page.wait_for_timeout(200)
        facts['open'] = page.evaluate(probe)
        page.locator('.call-mark-end').click()
        facts['ended'], facts['place'] = page.evaluate("[window.__testCallMark.ended, document.documentElement.dataset.placeOpen]")
        page.locator('#place-window').screenshot(path=str(tmp_path / 'window.png'))
    finally:
        evidence(tmp_path, f'place-call-mark-{"x".join(map(str, size))}{way}-{shell_ui["engine"]}', facts)
        page.close()
    left, top, right, bottom = facts['open']['mark']
    assert row <= top and bottom <= facts['open']['window'][1] and 0 <= left and right <= size[0], facts
    assert abs((left + right) / 2 - size[0] / 2) <= 1 and bottom - top <= 48, facts
    assert (facts['ended'], facts['place']) == (1, 'files'), 'End ends the call, and the place stays'
    assert facts['open']['list'] == facts['room']['list'], ('the list keeps the room it had', facts)
