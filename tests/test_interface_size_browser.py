"""Settings › Appearance › Interface size on the real SPA (owner 23.10: one slider, smaller than 90 % too).

Static-server fixture with synthetic API rows (test_subscription_setup_browser); no runtime starts. Three surfaces:
a browser on a computer (the slider gives way to the browser's own zoom keys), the desktop app (a recorder stands in
for its bridge: the slider and ⌘ + − 0 set the window's size there) and a phone (mobile Chromium honours the viewport
meta, so the page is laid out at another width). The engines' own page zoom was measured on a real WKWebView for the
design, not here.

One thing a size other than 100 % must not do is tested here as well: an empty field draws no scroll bar. WebKit lays
a textarea's placeholder out zoom times as wide as the field (measured in the desktop app's WKWebView under its page
zoom, and the same under CSS zoom in the WebKit this lane runs), which drew a sideways bar under an empty field; and an
example of several lines that wrapped past its field's rows drew one down its side (MCP's Arguments, one per line).
"""
from __future__ import annotations

import json

import pytest

from tests import test_subscription_setup_browser as setup_browser
from tests.settings_browser_helpers import open_settings, settings_page, top_path
from tests.test_design_system_gate_browser import open_nav, rest, seed_page, settle
from tests.test_segmented_layout_browser import _PLACE as PLACE_SHEET

subscription_ui = setup_browser.subscription_ui
pytestmark = [pytest.mark.ui_browser]

BRIDGE = """(() => {
    window.__sizes = [];
    window.pywebview = {api: {
        shell_info: async () => ({interface_size: {supported: true, min: 50, max: 200, step: 5, percent: 100}}),
        set_interface_size: async (percent, page, sequence) => { window.__sizes.push(percent); return {ok: true, percent}; },
    }};
    addEventListener('DOMContentLoaded', () => setTimeout(() => dispatchEvent(new Event('pywebviewready')), 50));
})();"""
FACTS = """() => {
    const block = document.querySelector('[data-interface-size]');
    const input = block.querySelector('[data-interface-size-input]');
    // Where the note stands: inside the Size row, and how far the row's words stop short of its end (an empty end
    // column would hold them a gap short); the row's lines and its insets above its name and below its last line (an
    // empty third line would add a gap under the words); whether the note, and Language's state, start under the line
    // before them (null: no state written).
    const row = block.querySelector('[data-setting-row="appearance:size"]'), box = row.getBoundingClientRect();
    const style = getComputedStyle(row), name = row.querySelector('.ui-row-title').getBoundingClientRect();
    const below = (fact, line) => (fact?.textContent ? fact.getBoundingClientRect().top >= line.getBoundingClientRect().bottom - 1 : null);
    const within = (el) => { const r = el.getBoundingClientRect();
        return r.left >= box.left && r.right <= box.right + 0.5 && r.top >= box.top && r.bottom <= box.bottom + 0.5; };
    return {rowHidden: block.querySelector('[data-interface-size-row]').hidden, min: input.min, max: input.max,
            value: input.value, shown: block.querySelector('[data-interface-size-value]').textContent,
            note: block.querySelector('[data-interface-size-note]').textContent, innerWidth,
            notes: document.querySelectorAll('[data-interface-size-note]').length,
            noteInRow: within(block.querySelector('[data-interface-size-note]')),
            noteBelow: below(block.querySelector('[data-interface-size-note]'), row.querySelector('[data-setting-meta]')),
            languageBelow: below(document.getElementById('ui-language-status'), document.getElementById('ui-language-help')),
            sliderInRow: within(block.querySelector('[data-interface-size-input]')),
            wordsShort: box.right - parseFloat(style.paddingRight) - row.querySelector('.ui-row-meta').getBoundingClientRect().right,
            tracks: style.gridTemplateRows.split(' ').length,
            insets: [name.top - box.top - parseFloat(style.borderTopWidth),
                box.bottom - parseFloat(style.borderBottomWidth) - row.querySelector('.ui-row-meta').getBoundingClientRect().bottom],
            meta: document.querySelector('meta[name="viewport"]').getAttribute('content')};
}"""


# The note's type and ink beside the caption's and the owner's chosen variant's (body size, its line height, the
# secondary ink), each resolved inside the Size row's own line.
LOOKS = """() => {
    const row = document.querySelector('[data-setting-row="appearance:size"]'), meta = row.querySelector('.ui-row-meta');
    const look = (el) => { const style = getComputedStyle(el); return [style.fontSize, style.lineHeight, style.color]; };
    const probe = meta.appendChild(document.createElement('span'));
    probe.style.cssText = 'font-size: var(--type-body); line-height: var(--line-body); color: var(--text-secondary)';
    const body = look(probe);
    probe.remove();
    return {note: look(row.querySelector('[data-interface-size-note]')), caption: look(row.querySelector('[data-setting-meta]')), body};
}"""


def _appearance(page):
    open_nav(page, 'settings')
    open_settings(page, 'appearance')
    page.locator('[data-interface-size]').scroll_into_view_if_needed()
    rest(page)


def _shown_level(page):
    """The Settings page on screen now: the scroller that holds its controls."""
    return settings_page(page, top_path(page))


def _slide_to(page, value):
    page.locator('[data-interface-size-input]').evaluate(
        """(el, value) => { el.value = String(value); el.dispatchEvent(new Event('input', {bubbles: true}));
        el.dispatchEvent(new Event('change', {bubbles: true})); }""", value)


@pytest.fixture(params=['chromium', 'webkit'])
def size_ui(request, monkeypatch):
    monkeypatch.setenv('OUROBOROS_UI_BROWSER_ENGINE', request.param)
    ui = request.getfixturevalue('subscription_ui')
    ui['engine'] = request.param
    return ui


def test_a_browser_keeps_its_own_zoom_and_the_control_names_its_keys(size_ui):
    page = seed_page(size_ui, 1280, 860)
    try:
        page.goto(size_ui['url'])
        _appearance(page)
        facts = page.evaluate(FACTS)
        assert facts['rowHidden'], facts
        assert 'This browser sets the size of the page' in facts['note'], facts
        # The keys are named in the Size row itself, once, and its words take the whole row (#4375 item 2, owner
        # 27.11.2026), in a narrow pane and in one wide enough to hold a slider beside the words: no empty column is
        # left where the slider would stand, and no empty line under the words (its two lines, equal insets). The note
        # takes its own line under the caption, as Language's state does under its words, wherever both would fit.
        assert facts['notes'] == 1 and facts['noteInRow'] and facts['wordsShort'] <= 1, facts
        assert facts['tracks'] == 2 and abs(facts['insets'][0] - facts['insets'][1]) <= 1, facts
        assert (facts['noteBelow'], facts['languageBelow']) == (True, True), facts
        # With no slider the keys are the row's only way to change the size: the owner's chosen body type and ink.
        looks = page.evaluate(LOOKS)
        assert looks['note'] == looks['body'] != looks['caption'], looks
        setup_browser.capture(page, f"size-row-browser-{size_ui['engine']}")
        page.set_viewport_size({'width': 1700, 'height': 860})
        rest(page)
        wide = page.evaluate(FACTS)
        assert wide['noteInRow'] and wide['wordsShort'] <= 1, wide
        assert wide['tracks'] == 2 and abs(wide['insets'][0] - wide['insets'][1]) <= 1, wide
        assert (wide['noteBelow'], wide['languageBelow']) == (True, True), wide
    finally:
        page.close()


def test_the_desktop_app_slider_and_keys_set_the_windows_own_size(size_ui):
    page = seed_page(size_ui, 1280, 860)
    page.add_init_script(BRIDGE)
    try:
        page.goto(size_ui['url'])
        _appearance(page)
        page.wait_for_function("!document.querySelector('[data-interface-size-row]').hidden")
        facts = page.evaluate(FACTS)
        assert facts['min'] == '50' and facts['max'] == '200' and facts['value'] == '100', facts
        assert 'For this window' in facts['note'], facts
        # The window's own slider stays in the Size row, and the note stands in the same row (once) after its line,
        # the quiet status of that line.
        assert facts['notes'] == 1 and facts['noteInRow'] and facts['sliderInRow'], facts
        looks = page.evaluate(LOOKS)
        assert looks['note'] == looks['caption'] != looks['body'], looks
        setup_browser.capture(page, f"size-row-app-{size_ui['engine']}")
        _slide_to(page, 80)
        page.wait_for_function("window.__sizes.length === 1")
        assert page.evaluate('window.__sizes') == [80], 'below 90 % (owner 23.10)'
        modifier = 'Meta' if page.evaluate("/Mac/.test(navigator.platform)") else 'Control'
        page.keyboard.press(f'{modifier}+Equal')
        page.wait_for_function("window.__sizes.length === 2")
        page.keyboard.press(f'{modifier}+Digit0')
        page.wait_for_function("window.__sizes.length === 3")
        assert page.evaluate('window.__sizes') == [80, 90, 100]
        assert page.evaluate(FACTS)['shown'] == '100%'
    finally:
        page.close()


def test_a_phone_lays_the_page_out_at_another_width(subscription_ui, monkeypatch):
    monkeypatch.setenv('OUROBOROS_UI_BROWSER_ENGINE', 'chromium')
    page = subscription_ui['new_page'](viewport={'width': 390, 'height': 844}, has_touch=True, is_mobile=True)
    try:
        page.goto(subscription_ui['url'])
        _appearance(page)
        page.wait_for_function("!document.querySelector('[data-interface-size-row]').hidden")
        facts = page.evaluate(FACTS)
        assert facts['min'] == '75' and facts['max'] == '120' and facts['innerWidth'] == 390, facts
        _slide_to(page, 120)
        page.wait_for_function("innerWidth === 325")
        facts = page.evaluate(FACTS)
        assert facts['meta'].startswith('width=325, initial-scale=1.2'), facts
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1"), 'nothing scrolls sideways'
        # A split screen: narrower, still portrait; 360 px allows 110 % at most, and 390 px brings back the owner's 120 %.
        page.set_viewport_size({'width': 360, 'height': 844})
        page.wait_for_function("document.documentElement.clientWidth === 327 && ouroViewportScale.percent === 110")
        page.set_viewport_size({'width': 390, 'height': 844})
        page.wait_for_function("document.documentElement.clientWidth === 325 && ouroViewportScale.percent === 120")
        assert page.evaluate(FACTS)['value'] == '120'
        _slide_to(page, 80)  # smaller than 90 % (owner 23.10): 488 px laid out, all of them on the screen
        page.wait_for_function("document.documentElement.clientWidth === 488")
        _expect_room_fills_screen(page)
        assert page.evaluate(FACTS)['meta'].startswith('width=488, initial-scale=0.79918'), page.evaluate(FACTS)
        # The size is stored only once the screen has laid it out (two frames on, web/theme.js): a reload before that
        # starts at the size stored before it.
        page.wait_for_function("localStorage.getItem('ouroboros.interface-size') === '80'")
        subscription_ui['errors'].watch(page)  # the reload may cut off this page's own reads; other pages stay strict
        page.reload()
        page.wait_for_function("document.documentElement.clientWidth === 488")  # the stored size is the first layout
        _expect_room_fills_screen(page)
    finally:
        page.close()


def _expect_room_fills_screen(page):
    """The room is as tall as the screen shows; a size below 100 % once read as a pinch and kept the old height."""
    try:
        page.wait_for_function("Math.abs(document.getElementById('app').getBoundingClientRect().bottom"
                               " - visualViewport.height) <= 1.5", timeout=5000)
    except Exception:
        pass
    room = page.evaluate("() => ({bottom: document.getElementById('app').getBoundingClientRect().bottom,"
                         " screen: visualViewport.height, vvh: getComputedStyle(document.documentElement)"
                         ".getPropertyValue('--vvh')})")
    assert abs(room['bottom'] - room['screen']) <= 1.5, room


@pytest.mark.parametrize('theme,width,height', [('light', 1280, 860), ('dark', 390, 844)])
@pytest.mark.parametrize('mode', ['pending', 'missing', 'error', 'unsupported', 'supported'])
def test_window_capability_facts_survive_the_real_settings_flow(subscription_ui, theme, width, height, mode):
    """Real page and controls, recording bridge only; no OS permission or update is invoked."""
    import json

    page = seed_page(subscription_ui, width, height, touch=False)
    page.add_init_script("localStorage.setItem('ouroboros.theme', " + json.dumps(theme) + ");")
    page.add_init_script("""(() => {
        window.__factsMode = MODE;
        window.__sizes = [];
        window.__factsApi = {
            shell_info: async () => {
                if (window.__factsMode === 'error') throw new Error('controlled bridge read failure');
                return {shell_version: '7.7.0', persistent_storage: true,
                    interface_size: {supported: window.__factsMode !== 'unsupported', min: 50, max: 200, percent: 100}};
            },
            set_interface_size: async percent => { window.__sizes.push(percent); return {ok: true, percent}; },
        };
        window.pywebview = window.__factsMode === 'pending' ? {} : {api:
            window.__factsMode === 'missing' ? {request_attention: async () => ({})} : window.__factsApi};
    })();""".replace('MODE', json.dumps(mode)))
    expected = {
        'pending': '',
        'missing': 'This desktop app cannot change its size.',
        'error': 'Could not read whether this window can change its size.',
        'unsupported': 'This window cannot change its size.',
        'supported': 'For this window;',
    }
    try:
        page.goto(subscription_ui['url'])
        _appearance(page)
        page.wait_for_function("expected => document.querySelector('[data-interface-size-note]').textContent.startsWith(expected)",
                               arg=expected[mode])
        facts = page.evaluate(FACTS)
        assert facts['note'].startswith(expected[mode]), facts
        assert facts['rowHidden'] == (mode != 'supported'), facts
        # Without the slider the note says how size works here in the owner's chosen body type; beside it, quietly.
        looks = page.evaluate(LOOKS)
        assert looks['note'] == looks['caption' if mode == 'supported' else 'body'], (mode, looks)
        assert not any(word in facts['note'].lower() for word in ('update', 'restart', 'reinstall')), facts
        assert page.locator('[data-interface-size] a').count() == 0
        setup_browser.capture(page, f'window-facts-{mode}-{theme}')
        if mode in {'pending', 'error'}:
            page.evaluate("() => {window.__factsMode = 'supported'; window.pywebview.api = window.__factsApi;"
                          "dispatchEvent(new Event('pywebviewready'));}")
            page.wait_for_function("!document.querySelector('[data-interface-size-row]').hidden")
        if mode in {'pending', 'error', 'supported'}:
            _slide_to(page, 80)
            page.wait_for_function("window.__sizes.includes(80)")
            page.evaluate("() => {window.__factsMode = 'error'; dispatchEvent(new Event('pywebviewready'));}")
            rest(page)
            facts = page.evaluate(FACTS)
            assert not facts['rowHidden'] and facts['value'] == '80', facts
            assert facts['note'].startswith('For this window;'), facts
            setup_browser.capture(page, f'window-facts-retained-{mode}-{theme}')
        assert _shown_level(page).evaluate(
            'e => e.scrollWidth <= e.clientWidth + 1'), 'the actual Settings scroller contains its controls'
        forbidden = {'/api/settings', '/api/update/prepare', '/api/update/apply', '/api/command'}
        assert not any(path in forbidden for path, _ in subscription_ui['posts']), \
            'viewing capability facts must not submit settings or update work'
    finally:
        page.close()


# A recording bridge whose calls go as the test says: `__reads`/`__sets` are 'answer', 'fail' or 'hold' (the call waits
# in `__held` until the test settles it). Nothing reaches an operating system.
RACE_BRIDGE = """(() => {
    window.__sizes = [];
    window.__answers = [];
    window.__held = [];
    window.__readCount = 0;
    window.__reads = READS;
    window.__sets = 'answer';
    window.__permission = 'not_determined';
    window.__percent = 100;
    // The window answers a call when it is made, as launcher_page_zoom.PageZoom does; 'hold' delays only the delivery.
    const go = (how, answer) => {
        if (how === 'fail') return Promise.reject(new Error('controlled bridge failure'));
        const value = answer();
        return how === 'hold' ? new Promise((resolve, reject) => { window.__held.push({resolve: () => resolve(value), reject}); })
            : Promise.resolve(value);
    };
    window.pywebview = {api: {
        shell_info: () => { window.__readCount += 1; return go(window.__reads, () => ({shell_version: '8.0.0',
            bundle_version: '7.7.0', persistent_storage: true, source_launcher: true, macos_source_entry: false,
            native_notifications: {available: true, status: window.__permission, platform: 'macos', reason: ''},
            interface_size: {supported: true, min: 50, max: 200, step: 5, percent: window.__percent}})); },
        // 'refuse' is PageZoom.request's 'unavailable': the size is stored, the window's own write was not scheduled.
        set_interface_size: percent => { window.__sizes.push(percent);
            const refused = window.__sets === 'refuse';
            return go(refused ? 'answer' : window.__sets, () => { window.__percent = percent;
                const answer = refused ? {ok: false, state: 'unavailable', percent} : {ok: true, state: 'scheduled', percent};
                window.__answers.push(answer);
                return answer; }); },
        show_native_notification: async () => ({ok: true, status: 'submitted'}),
        request_native_notifications: async () => { window.__permission = 'authorized';
            return {available: true, status: 'authorized', platform: 'macos', reason: ''}; },
    }};
})();"""
# The storage line stands on Appearance, the notifier's on Notifications: a page not on screen says ''.
LINES = """() => ({storage: document.querySelector('#page-settings [data-shell-storage-status]')?.textContent ?? '',
    notify: document.querySelector('#page-settings [data-notify-status]')?.textContent ?? ''})"""
# What the next chat frame would carry: the page's own controller (the same `ouroInterfaceSize`), read at send time.
SENT_SIZE = """async () => {
    const before = window.ouroInterfaceSize;
    const { clientSurfaceSnapshot } = await import('/static/modules/client_surface.js');
    return {size: clientSurfaceSnapshot().interface_size ?? null, same: window.ouroInterfaceSize === before};
}"""


@pytest.mark.parametrize('theme,width,height', [('light', 1280, 860), ('dark', 390, 844)])
@pytest.mark.parametrize('race', ['health', 'permission', 'size'])
def test_window_fact_races_keep_the_windows_newest_answer(subscription_ui, theme, width, height, race):
    """The three reviewed sequences on the real Settings page; a recording bridge, a held /api/health.

    health: the first shell read fails while /api/health is slow, the window answers meanwhile, and the stamped
    version arriving later must not replace that answer. permission: a shell kept through a failed read must not
    undo the permission the owner granted while that read was pending. size: a size the window never reported is
    the owner's choice on screen, not the window's size in the send-time fact, and choosing it again retries."""
    import json
    import time

    page = seed_page(subscription_ui, width, height, touch=False)
    page.add_init_script("localStorage.setItem('ouroboros.theme', " + json.dumps(theme) + ");")
    page.add_init_script("localStorage.setItem('ouroboros.notifications', "
                         + json.dumps(json.dumps({'enabled': True})) + ");")
    page.add_init_script(RACE_BRIDGE.replace('READS', json.dumps('fail' if race == 'health' else 'answer')))
    held, finished = [], []
    if race == 'health':
        page.route('**/api/health', lambda route: held.append(route))
        page.on('requestfinished', lambda request: finished.append(request.url) if '/api/health' in request.url else None)
    note = "expected => document.querySelector('[data-interface-size-note]').textContent.startsWith(expected)"
    try:
        page.goto(subscription_ui['url'])
        _appearance(page)
        if race == 'health':
            assert held, 'the shell read failed, so the stamped version was asked of the server'
            assert page.evaluate(LINES)['storage'] == '', 'nothing is claimed while the window has not answered'
            page.evaluate("() => { window.__reads = 'answer'; dispatchEvent(new Event('pywebviewready')); }")
            page.wait_for_function("() => document.querySelector('#page-settings [data-shell-storage-status]')"
                                   ".textContent.includes('source launcher')")
            answered = page.evaluate(LINES)
            waiting = list(held)
            page.unroute('**/api/health')
            for route in waiting:
                route.fulfill(json={'ok': True, 'version': 'fixture', 'app_version': '6.82.0'})
            deadline = time.monotonic() + 5
            while len(finished) < len(waiting) and time.monotonic() < deadline:
                page.wait_for_timeout(20)
            rest(page)
            settle(page)
            lines = page.evaluate(LINES)
            assert lines == answered, lines
            assert 'running without the app entry' in lines['storage'] and '6.82.0' not in lines['storage'], lines
        elif race == 'permission':
            open_settings(page, 'notifications')
            page.wait_for_function("() => document.querySelector('#page-settings [data-notify-status]')"
                                   ".textContent.includes('has not been asked yet')")
            page.evaluate("() => { window.__reads = 'hold'; dispatchEvent(new Event('pywebviewready')); }")
            page.locator('#page-settings [data-notify-test]').click()  # the owner's gesture: the system asks once
            page.wait_for_function("() => document.querySelector('#page-settings [data-notify-status]')"
                                   ".textContent.startsWith('System notifications are on')")
            page.evaluate("() => { window.__reads = 'fail';"
                          " window.__held.splice(0).forEach((read) => read.reject(new Error('controlled late failure'))); }")
            rest(page)
            settle(page)
            lines = page.evaluate(LINES)
            assert lines['notify'].startswith('System notifications are on'), lines
        else:
            page.wait_for_function("!document.querySelector('[data-interface-size-row]').hidden")
            assert page.evaluate(SENT_SIZE) == {'size': 100, 'same': True}
            page.evaluate("() => { window.__sets = 'fail'; window.__reads = 'fail'; }")
            _slide_to(page, 120)
            page.wait_for_function(note, arg='This window did not confirm')
            facts = page.evaluate(FACTS)
            assert facts['note'].startswith('This window did not confirm 120%.'), facts
            assert not facts['rowHidden'] and facts['value'] == '120' and facts['shown'] == '120%', facts
            assert page.locator('[data-interface-size-input]').is_enabled(), 'the control stays to try again'
            assert page.locator('[data-interface-size-reset]').is_enabled()
            assert page.evaluate(SENT_SIZE) == {'size': None, 'same': True}, 'an unreported size is no send-time fact'
        setup_browser.capture(page, f'window-race-{race}-{theme}')
        if race == 'size':
            page.evaluate("() => { window.__sets = 'answer'; window.__reads = 'answer'; }")
            _slide_to(page, 120)  # choosing the size again tries again
            page.wait_for_function(note, arg='For this window;')
            assert page.evaluate('window.__sizes') == [120, 120]
            assert page.evaluate(SENT_SIZE) == {'size': 120, 'same': True}
        assert _shown_level(page).evaluate(
            'e => e.scrollWidth <= e.clientWidth + 1'), 'the actual Settings scroller contains its controls'
        forbidden = {'/api/settings', '/api/update/prepare', '/api/update/apply', '/api/command'}
        assert not any(path in forbidden for path, _ in subscription_ui['posts']), \
            'the window facts must not submit settings or update work'
    finally:
        page.close()


@pytest.mark.parametrize('theme,width,height', [('light', 1280, 860), ('dark', 390, 844)])
@pytest.mark.parametrize('case', ['pending', 'refused', 'older-read'])
def test_a_size_is_the_windows_only_once_the_window_takes_it(subscription_ui, theme, width, height, case):
    """The boundary between a size asked and one the window took, on the real Settings page (recording bridge).

    pending: a held call shows the choice as waiting, the slider and keys stay live, nothing is sent as the window's
    size, and the window's answer makes it its size. refused: PageZoom's 'unavailable' carries the size it stored
    without applying it; that is no fact of the window's, nothing is polled, and a retry the window takes is one.
    older-read: a pywebviewready read answered at 100 % and delivered after 120 % was taken does not bring 100 % back,
    while a read begun later still speaks for the window."""
    import json

    page = seed_page(subscription_ui, width, height, touch=False)
    page.add_init_script("localStorage.setItem('ouroboros.theme', " + json.dumps(theme) + ");")
    page.add_init_script(RACE_BRIDGE.replace('READS', json.dumps('answer')))
    note = "expected => document.querySelector('[data-interface-size-note]').textContent.startsWith(expected)"
    taken = ("percent => document.querySelector('[data-interface-size-value]').textContent === percent + '%'"
             " && document.querySelector('[data-interface-size-note]').textContent.startsWith('For this window;')")
    try:
        page.goto(subscription_ui['url'])
        _appearance(page)
        page.wait_for_function("!document.querySelector('[data-interface-size-row]').hidden")
        assert page.evaluate(SENT_SIZE) == {'size': 100, 'same': True}
        if case == 'pending':
            page.evaluate("() => { window.__sets = 'hold'; }")
            _slide_to(page, 110)
            page.wait_for_function(note, arg='Waiting for this window to confirm 110%.')
            modifier = 'Meta' if page.evaluate("/Mac/.test(navigator.platform)") else 'Control'
            page.keyboard.press(f'{modifier}+Equal')  # the keys step on from the size on its way
            page.wait_for_function(note, arg='Waiting for this window to confirm 120%.')
            facts = page.evaluate(FACTS)
            assert not facts['rowHidden'] and facts['value'] == '120' and facts['shown'] == '120%', facts
            assert page.locator('[data-interface-size-input]').is_enabled(), 'the slider stays live'
            assert page.evaluate('window.__sizes') == [110, 120]
            assert page.evaluate(SENT_SIZE) == {'size': None, 'same': True}, 'a size on its way is no send-time fact'
            setup_browser.capture(page, f'window-size-pending-{theme}')
            page.evaluate("() => { window.__sets = 'answer'; window.__held.splice(0).forEach((call) => call.resolve()); }")
            page.wait_for_function(taken, arg=120)
            assert page.evaluate(SENT_SIZE) == {'size': 120, 'same': True}
        elif case == 'refused':
            reads = page.evaluate('window.__readCount')
            page.evaluate("() => { window.__sets = 'refuse'; }")
            _slide_to(page, 120)
            page.wait_for_function(note, arg='This window did not confirm 120%.')
            assert page.evaluate('window.__answers.at(-1)') == {'ok': False, 'state': 'unavailable', 'percent': 120}
            assert page.evaluate(SENT_SIZE) == {'size': None, 'same': True}, 'a refusal\'s percent is no fact'
            assert page.locator('[data-interface-size-input]').is_enabled(), 'the control stays to try again'
            rest(page)
            settle(page)
            assert page.evaluate('window.__readCount') == reads, 'nothing is polled after a refusal'
            setup_browser.capture(page, f'window-size-refused-{theme}')
            page.evaluate("() => { window.__sets = 'answer'; }")
            _slide_to(page, 120)  # the same choice again
            page.wait_for_function(taken, arg=120)
            assert page.evaluate('window.__answers.at(-1)') == {'ok': True, 'state': 'scheduled', 'percent': 120}
            assert page.evaluate(SENT_SIZE) == {'size': 120, 'same': True}
        else:
            page.evaluate("() => { window.__reads = 'hold'; dispatchEvent(new Event('pywebviewready'));"
                          " window.__reads = 'answer'; }")  # answered now, at 100 %, and delivered late
            _slide_to(page, 120)
            page.wait_for_function(taken, arg=120)
            page.evaluate("() => window.__held.splice(0).forEach((read) => read.resolve())")
            rest(page)
            settle(page)
            facts = page.evaluate(FACTS)
            assert facts['value'] == '120' and facts['note'].startswith('For this window;'), facts
            assert page.evaluate(SENT_SIZE) == {'size': 120, 'same': True}, 'the older 100 % does not come back'
            setup_browser.capture(page, f'window-size-older-read-{theme}')
            page.evaluate("() => { window.__percent = 140; dispatchEvent(new Event('pywebviewready')); }")
            page.wait_for_function(taken, arg=140)  # a read begun later still speaks for the window
            assert page.evaluate(SENT_SIZE) == {'size': 140, 'same': True}
        forbidden = {'/api/settings', '/api/update/prepare', '/api/update/apply', '/api/command'}
        assert not any(path in forbidden for path, _ in subscription_ui['posts']), \
            'the window facts must not submit settings or update work'
    finally:
        page.close()


# The multiline fields the product builds, as their builders write them (question_presentation.js, ui_primitives.js,
# place_connect.js, files.js), each empty with its placeholder, in a box of its own on the real page.
EMPTY_FIELDS = """() => {
    const host = document.createElement('div');
    host.style.cssText = 'position:fixed;inset:0;z-index:9999;overflow:auto;padding:16px;background:var(--bg-primary)';
    const field = (name, classes, placeholder) => `<textarea data-field="${name}" class="${classes}" rows="3"`
        + ` placeholder="${placeholder}" style="display:block;flex:none;width:420px;height:96px;min-height:0;margin:0 0 12px"></textarea>`;
    host.innerHTML = field('answer', 'chat-quiz-comment', 'Your answer or comment…')
        + field('plain', 'ui-control', 'When should Ouroboros use this?')
        + field('words', 'ui-control consciousness-owner-words', 'Who am I here? What may I do?')
        + field('code', 'files-editor ui-control ui-control-code', 'Start typing file contents...');
    document.body.append(host);
    return true;
}"""
# A bar takes its room out of the field's box: the room between the border box and the client box is the bar (the
# product's bar is 6 px; a pixel either way is the zoomed box's rounding). `sidewaysScroll` is whether a person can
# scroll the field sideways at all, `wider` how much there is to scroll.
BARS = """() => Object.fromEntries([...document.querySelectorAll('[data-field]')].map((field) => {
    const style = getComputedStyle(field), px = (value) => parseFloat(value) || 0;
    return [field.dataset.field, {
        sideways: Math.round(field.offsetHeight - field.clientHeight - px(style.borderTopWidth) - px(style.borderBottomWidth)),
        down: Math.round(field.offsetWidth - field.clientWidth - px(style.borderLeftWidth) - px(style.borderRightWidth)),
        sidewaysScroll: ['auto', 'scroll'].includes(style.overflowX), wider: field.scrollWidth - field.clientWidth}];
}))"""


@pytest.mark.parametrize('zoom', ['1', '1.25', '1.5'])
def test_an_empty_field_draws_no_scroll_bar_at_a_larger_size(size_ui, zoom):
    page = seed_page(size_ui, 1280, 860)
    try:
        page.goto(size_ui['url'])
        settle(page)
        assert page.evaluate(EMPTY_FIELDS)
        # The window's page zoom is the engine's; CSS zoom on the root gives its fields the same layout here.
        page.evaluate("(zoom) => { document.documentElement.style.zoom = zoom; }", zoom)
        settle(page)
        empty = page.evaluate(BARS)
        assert set(empty) == {'answer', 'plain', 'words', 'code'}, empty
        assert all(bars['sideways'] < 3 and bars['down'] < 3 for bars in empty.values()), (size_ui['engine'], zoom, empty)
        # With words in it a field scrolls what it holds: a code field's long line sideways, wrapping words never.
        page.locator('[data-field="code"]').fill('x' * 400)
        page.locator('[data-field="answer"]').fill('word ' * 12)
        settle(page)
        filled = page.evaluate(BARS)
        assert filled['code']['sidewaysScroll'] and filled['code']['wider'] > 100, (size_ui['engine'], zoom, filled)
        assert filled['answer']['sideways'] < 3 and filled['answer']['wider'] <= 1, (size_ui['engine'], zoom, filled)
    finally:
        page.close()


def test_an_author_rule_after_the_kit_keeps_its_sideways_scroll_on_an_empty_field(size_ui):
    """The empty-field rule is the kit's default, not a lock: it has the specificity of a plain element rule, so an
    author's later `textarea.notes { overflow-x: scroll }` (docs/development/11-design-system.md) still wins."""
    page = seed_page(size_ui, 1280, 860)
    try:
        page.goto(size_ui['url'])
        settle(page)
        assert page.evaluate(EMPTY_FIELDS)
        assert page.evaluate("""() => {
            const style = document.createElement('style');
            style.textContent = 'textarea.ui-control-author { overflow-x: scroll; }';
            document.head.append(style);
            document.querySelector('[data-field="plain"]').classList.add('ui-control-author');
            return true;
        }""")
        settle(page)
        fields = page.evaluate(BARS)
        assert fields['plain']['sidewaysScroll'], (size_ui['engine'], fields)
        assert not fields['words']['sidewaysScroll'], (size_ui['engine'], fields)
    finally:
        page.close()


ARGS = """() => { const field = document.querySelector('[data-mcp-card] [data-mcp-field="args"]');
    const style = getComputedStyle(field), px = (value) => parseFloat(value) || 0;
    return {empty: field.matches(':placeholder-shown'), lines: field.placeholder.split('\\n').length, rows: field.rows,
        sideways: Math.round(field.offsetHeight - field.clientHeight - px(style.borderTopWidth) - px(style.borderBottomWidth)),
        down: Math.round(field.offsetWidth - field.clientWidth - px(style.borderLeftWidth) - px(style.borderRightWidth)),
        taller: field.scrollHeight - field.clientHeight, wider: field.scrollWidth - field.clientWidth,
        sidewaysScroll: ['auto', 'scroll'].includes(style.overflowX)}; }"""


def test_a_field_of_one_value_per_line_keeps_its_example_inside_its_rows(size_ui):
    """MCP's Arguments take one argument per line (mcp_settings.js): no line wraps into what reads as two, so the
    three-line example stands in the field's three rows at every width and size, and a long argument scrolls sideways."""
    page = seed_page(size_ui, 1280, 860)
    try:
        page.goto(size_ui['url'])
        open_nav(page, 'settings')
        level = open_settings(page, 'tools')
        level.locator('[data-tools-add]').click()
        card = page.locator('[data-mcp-card]:visible')
        card.locator('[data-mcp-field="transport"]').select_option('stdio')
        card.locator('[data-mcp-more] summary').click()
        seen = {}
        for width in (1280, 800, 440):
            page.set_viewport_size({'width': width, 'height': 860})
            for zoom in ('1', '1.25', '0.5'):
                page.evaluate("(zoom) => { document.documentElement.style.zoom = zoom; }", zoom)
                settle(page)
                seen[(width, zoom)] = page.evaluate(ARGS)
        assert all(field['empty'] and field['lines'] == field['rows'] == 3 for field in seen.values()), seen
        assert all(field['sideways'] < 3 and field['down'] < 3 and field['taller'] <= 1 for field in seen.values()), (
            size_ui['engine'], seen)
        page.evaluate("() => { document.documentElement.style.zoom = '1'; }")
        card.locator('[data-mcp-field="args"]').fill('--header=' + 'x' * 300)
        settle(page)
        long = page.evaluate(ARGS)
        assert long['sidewaysScroll'] and long['wider'] > 100 and long['taller'] <= 1, (size_ui['engine'], long)
    finally:
        page.close()


# The two fields whose guidance runs to several lines, as the product draws them (#4381): a place's New note on the real
# place sheet (two rows beside notes, six without) and setup's agent Description on the real card of a new row. The
# guidance is the field's description, under it, while the field itself holds no example: empty, it draws no bar and has
# nothing to scroll at any width, Interface size, translation or direction; with words it grows and scrolls as before.
GUIDED = """(field) => {
    const style = getComputedStyle(field), px = (value) => parseFloat(value) || 0;
    const help = document.getElementById((field.getAttribute('aria-describedby') || '').split(' ').at(-1));
    const shown = help?.getBoundingClientRect();
    // What a person reads of the guidance: every line of its text inside its own box (nothing cut or run past it, in
    // either axis) and the box under the field.
    const lines = help ? (() => { const range = document.createRange(); range.selectNodeContents(help); return [...range.getClientRects()]; })() : [];
    const inside = (r) => r.left >= shown.left - 1 && r.right <= shown.right + 1 && r.top >= shown.top - 1 && r.bottom <= shown.bottom + 1;
    return {sideways: Math.round(field.offsetHeight - field.clientHeight - px(style.borderTopWidth) - px(style.borderBottomWidth)),
        down: Math.round(field.offsetWidth - field.clientWidth - px(style.borderLeftWidth) - px(style.borderRightWidth)),
        taller: field.scrollHeight - field.clientHeight, height: field.clientHeight,
        wider: ['auto', 'scroll'].includes(style.overflowX) ? field.scrollWidth - field.clientWidth : 0,
        scrolls: ['auto', 'scroll'].includes(style.overflowY), example: field.placeholder,
        help: help?.classList.contains('ui-field-help') && shown.width > 0 && shown.height > 0 ? help.textContent : '',
        readable: Boolean(lines.length) && lines.every(inside) && help.scrollWidth <= help.clientWidth + 1
            && help.scrollHeight <= help.clientHeight + 1 && shown.top >= field.getBoundingClientRect().bottom - 1,
        reach: px(style.minHeight) - px(getComputedStyle(document.documentElement).getPropertyValue('--touch-target-min'))};
}"""
QUESTIONS = 'Who am I here? What may I do? What calls me at once? What matters here? What must I never do? What do you want to see afterwards?'
LONG = 'Кто я здесь и от чьего имени я говорю? Что мне можно делать без спроса? Что зовёт меня немедленно? Что здесь важно?'
ASK = 'When should Ouroboros choose this subagent?'
LONG_ASK = 'В каких обстоятельствах Уроборосу следует выбрать именно этого вспомогательного агента для выполнения задачи?'


def _quiet(state, where):
    assert state['sideways'] < 3 and state['down'] < 3, (where, state)  # no bar drawn (a pixel either way is rounding)
    assert state['taller'] <= 1 and state['wider'] <= 1, (where, state)  # and nothing to scroll
    assert state['readable'], (where, state)  # and the guidance whole under it


def _at(page, width, zoom):
    page.set_viewport_size({'width': width, 'height': 844})
    page.evaluate("(zoom) => { document.documentElement.style.zoom = zoom; }", zoom)
    settle(page)


def _sweep(page, field, where, sizes):
    for width, zoom in sizes:
        _at(page, width, zoom)
        _quiet(field.evaluate(GUIDED), (*where, width, zoom))
    page.evaluate("() => { document.documentElement.style.zoom = ''; }")


def _translated(page, field, where, words):
    """A long translation, right to left, at the largest size on the narrowest screen: the field as quiet and its
    guidance whole under it, empty and with one character typed; then the field as before (ltr, 100 %)."""
    help_id = field.get_attribute('aria-describedby').split(' ')[-1]
    page.evaluate("([id, words]) => { document.documentElement.dir = 'rtl'; document.getElementById(id).textContent = words; }",
                  [help_id, words])
    _at(page, 320, '1.75')
    _quiet(field.evaluate(GUIDED), (*where, 'rtl-empty'))
    field.fill('x')  # one character: the field as before, its guidance still readable beside the words
    typed = field.evaluate(GUIDED)
    _quiet(typed, (*where, 'rtl-typed'))
    assert typed['help'] == words, typed
    page.evaluate("() => { document.documentElement.dir = 'ltr'; document.documentElement.style.zoom = ''; }")
    return typed


SIZES = [(width, zoom) for width in (320, 390, 520, 1280) for zoom in ('1', '1.25', '1.75')]


def test_guidance_of_several_lines_stands_under_its_empty_field(size_ui):
    places = json.loads((setup_browser.WEB / 'tests/fixtures/consciousness_contract.json').read_text(encoding='utf-8'))['places']
    page = seed_page(size_ui, 390, 844)
    try:
        page.goto(size_ui['url'])
        settle(page)
        for notes in (places['places'][0]['notes'], []):
            raw = {**places, 'places': [{**places['places'][0], 'notes': notes}]}
            page.evaluate(PLACE_SHEET, raw)
            field = page.locator('dialog[open] [data-place-draft="note"]')
            field.wait_for(state='visible')
            assert field.get_attribute('rows') == ('2' if notes else '6')
            _sweep(page, field, (size_ui['engine'], 'note', len(notes)), SIZES)
            empty = field.evaluate(GUIDED)
            assert empty['example'] == '' and empty['help'] == QUESTIONS, empty
            _translated(page, field, (size_ui['engine'], 'note', len(notes)), LONG)
            field.fill('\n'.join(['a line of the note'] * 30))
            assert field.evaluate(GUIDED)['taller'] > 100 and field.evaluate(GUIDED)['scrolls']
            page.click('dialog[open] [data-place-close]')
            page.wait_for_function("() => !document.querySelector('dialog[open]')")
    finally:
        page.close()
    # Setup's card on phones (a finger's page: the field is never under the control's reach) and on a desk, swept as the
    # note is; the narrow phone also with a long translation right to left.
    for width, touch in ((320, True), (390, True), (1280, False)):
        page = size_ui['new_page'](viewport={'width': width, 'height': 844}, has_touch=touch)
        try:
            page.goto(size_ui['url'] + '/onboarding')
            page.wait_for_selector('#quick-start-btn:not([hidden])')
            page.click('#next-btn')
            page.locator('details:has(#onboarding-available-subagents) > summary').click()
            page.locator('#onboarding-available-subagents [data-subagent-add]').click()
            field = page.locator('#onboarding-available-subagents [data-subagent-row]').last.locator('[data-subagent-field="recommended_use"]')
            field.wait_for(state='visible')
            assert field.evaluate(GUIDED)['reach'] >= 0, field.evaluate(GUIDED)
            _sweep(page, field, (size_ui['engine'], 'description', width), [(width, zoom) for zoom in ('1', '1.25', '1.75')])
            _at(page, width, '1')
            empty = field.evaluate(GUIDED)
            assert empty['example'] == '' and empty['help'] == ASK, empty
            if width == 320:
                typed = _translated(page, field, (size_ui['engine'], 'description'), LONG_ASK)
            else:
                field.fill('x')
                typed = field.evaluate(GUIDED)
                _quiet(typed, (size_ui['engine'], 'description-typed', width))
            _at(page, width, '1')
            typed = field.evaluate(GUIDED)
            field.fill('\n'.join(['a use of this agent'] * 12))  # grows to its cap of four lines, then scrolls
            filled = field.evaluate(GUIDED)
            assert filled['height'] > typed['height'] * 2 and filled['taller'] > 0 and filled['scrolls'], (typed, filled)
            assert filled['help'], filled
        finally:
            page.close()
