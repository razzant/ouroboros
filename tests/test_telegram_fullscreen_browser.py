"""Telegram fullscreen and the screen's edges on the production SPA (web/modules/host_telegram.js; style.css
"Telegram's edges"), in WebKit and Chromium.

The Telegram SDK is a stand-in (tests/_phone_room_shared.py ``telegram_sdk``) answering as Bot API 8.0 documents:
a request is acknowledged later by ``fullscreenChanged`` with ``isFullscreen``, or refused by ``fullscreenFailed``.
Its insets are the test's numbers, not a device's; no Telegram client or iPhone is involved. Uses the
static-server/API fixture; never starts the runtime.
"""
from __future__ import annotations

from urllib.parse import parse_qs, urlparse

import pytest

from tests._phone_room_shared import (
    VIEWPORT, boot, facts, history, offer_update, shot, tap_center, telegram_page, telegram_sdk,
)
from tests.test_design_system_gate_browser import open_nav, rest, seed_page, settle
from tests.test_shell_interactions_browser import open_drawer, open_project, shell_ui
from tests.test_subscription_setup_browser import subscription_ui

pytestmark = [pytest.mark.ui_browser]
__all__ = ['shell_ui', 'subscription_ui']


MODE = "() => document.documentElement.dataset.telegramFullscreen ?? null"
CALLS = "() => window.__tg ? [...window.__tg.calls] : null"
EDGES = """() => {
    const px = (el, prop) => el ? parseFloat(getComputedStyle(el)[prop]) : null;
    const rect = (sel) => { const el = document.querySelector(sel); if (!el || !el.getClientRects().length) return null;
        const r = el.getBoundingClientRect(); return {left: r.left, right: innerWidth - r.right, top: r.top}; };
    return {app: {left: px(document.getElementById('app'), 'marginLeft'), right: px(document.getElementById('app'), 'marginRight')},
        header: px(document.querySelector('#page-chat .app-page-header'), 'paddingTop'),
        sidebarHead: px(document.querySelector('.sidebar-head'), 'paddingTop'),
        composer: px(document.getElementById('chat-input-area'), 'paddingBottom'),
        room: rect('#content'), drawer: rect('#primary-sidebar'), project: rect('.project-panel.open'),
        projectBar: px(document.querySelector('.project-panel-bar'), 'paddingTop'),
        sideways: document.scrollingElement.scrollWidth - innerWidth};
}"""
# A room's bar in Telegram's shared row (DESIGN "Telegram's shared row"): its box, its reserves for Telegram's two
# controls, and whether the room's own × is drawn.
ROW = """(sel) => { const bar = document.querySelector(sel); const s = getComputedStyle(bar);
    const close = document.querySelector('.project-panel.open .project-panel-close');
    return {top: parseFloat(s.paddingTop), height: bar.getBoundingClientRect().height,
        start: parseFloat(s.paddingLeft), end: parseFloat(s.paddingRight),
        closeShown: !!(close && close.getClientRects().length && getComputedStyle(close).display !== 'none')}; }"""
# Where the closed drawer's painted part begins on screen (its translate and its clip): never beside an inset room.
DRAWER_SHOWS_FROM = r"""() => {
    const s = document.getElementById('primary-sidebar'), r = s.getBoundingClientRect();
    const clip = /^inset\(\S+ \S+ \S+ ([\d.]+)(%|px)\)$/.exec(getComputedStyle(s).clipPath);
    return r.left + (clip ? (clip[2] === '%' ? r.width * clip[1] / 100 : Number(clip[1])) : 0);
}"""


def test_fullscreen_is_asked_once_acknowledged_only_by_telegram_and_an_exit_is_never_undone(shell_ui):
    sdk = telegram_sdk(fullscreen='grant', insets={'top': 47, 'bottom': 34, 'left': 20, 'right': 12}, content={'top': 46})
    page = telegram_page(seed_page, shell_ui, 390, 844, sdk)
    boot(page, shell_ui)
    page.wait_for_function("() => document.documentElement.dataset.telegramFullscreen === 'active'")
    calls = page.evaluate(CALLS)
    assert calls.count('requestFullscreen') == 1 and calls.index('expand') < calls.index('requestFullscreen'), calls
    edges = page.evaluate(EDGES)
    # The room's bar is Telegram's row: it starts under the status bar (47) and is the row's height (46), clear of
    # Telegram's Close (no layer open) and its ⌄ ··· (owner 17.11 1A); the sides are the shell's.
    assert edges['app'] == {'left': 20, 'right': 12} and edges['header'] == 47 and edges['sideways'] <= 0, edges
    main_row = page.evaluate(ROW, '#page-chat .app-page-header')
    assert main_row['height'] == 93 and main_row['start'] == 124 and main_row['end'] == 102, main_row
    assert edges['room']['left'] == 20 and edges['room']['right'] == 12, edges
    assert edges['composer'] == 34, 'the composer keeps the bottom inset'
    shot(page, f'telegram-fullscreen-main-{shell_ui["engine"]}')  # before the edge check: a failure keeps its frame
    assert page.evaluate(DRAWER_SHOWS_FROM) >= 19.5, 'the closed drawer never shows beside the inset room'
    page.locator('[data-mobile-nav-toggle]:visible').first.click()
    page.wait_for_function("() => window.__ouroLayers.top() === 'drawer'")
    rest(page)
    drawer = page.evaluate(EDGES)
    assert drawer['drawer']['left'] == 20, drawer
    shot(page, f'telegram-fullscreen-drawer-{shell_ui["engine"]}')
    page.locator('.nav-drawer-backdrop').click()
    page.wait_for_function("() => window.__ouroLayers.size() === 0")
    rest(page)
    assert page.evaluate(DRAWER_SHOWS_FROM) >= 19.5, 'closed again, it is unseen again'
    open_project(page)
    rest(page)
    project = page.evaluate(EDGES)
    assert project['project']['left'] == 20 and project['project']['right'] == 12, project
    # An open room is a layer: Telegram draws its Back, the bar keeps that narrower reserve and the room's × gives way.
    project_row = page.evaluate(ROW, '.project-panel.open .project-panel-bar')
    assert project_row['top'] == 47 and project_row['start'] == 104 and not project_row['closeShown'], project_row
    assert page.evaluate(DRAWER_SHOWS_FROM) >= 19.5
    assert page.evaluate("getComputedStyle(document.querySelector('.project-panel')).boxShadow") == 'none', \
        'no shadow of the docked panel falls into the inset'
    shot(page, f'telegram-fullscreen-project-{shell_ui["engine"]}')
    # The keyboard's fixed room keeps the same edges.
    page.locator('textarea.chat-input:visible').focus()
    page.evaluate("() => { const vv = window.visualViewport; Object.defineProperty(vv, 'height', {configurable: true, value: 420}); vv.dispatchEvent(new Event('resize')); }")
    page.wait_for_function("document.body.classList.contains('keyboard-open')")
    settle(page)
    keyboard = page.evaluate(EDGES)
    assert keyboard['project']['left'] == 20 and keyboard['project']['right'] == 12 and keyboard['sideways'] <= 0, keyboard
    # The owner leaves fullscreen in Telegram: the page follows and asks nothing again.
    page.evaluate('window.__tg.exit()')
    page.wait_for_function("() => document.documentElement.dataset.telegramFullscreen === 'expanded'")
    page.wait_for_timeout(300)
    assert page.evaluate(CALLS).count('requestFullscreen') == 1
    # Out of fullscreen the bar is the page's own again: no reserve for Telegram's row, and the room's × is drawn.
    expanded_row = page.evaluate(ROW, '.project-panel.open .project-panel-bar')
    assert expanded_row['start'] not in (104, 124) and expanded_row['closeShown'], expanded_row
    facts(f'telegram-fullscreen-edges-{shell_ui["engine"]}', {'main': edges, 'drawer': drawer, 'project': project,
                                                              'keyboard': keyboard, 'calls': page.evaluate(CALLS)})


# Two frames into a close (Opus R1 probe): what the drawer paints and whether its left strip (×, icons) still shows.
CLOSE_START = """async () => {
    const sidebar = document.getElementById('primary-sidebar');
    document.querySelector('.nav-drawer-backdrop').click();
    await new Promise(res => requestAnimationFrame(() => requestAnimationFrame(res)));
    return {open: sidebar.classList.contains('open'), clip: getComputedStyle(sidebar).clipPath,
        showsFrom: (""" + DRAWER_SHOWS_FROM + """)()};
}"""


@pytest.mark.parametrize('side', [0, 20], ids=['no-side-inset', 'left-inset'])
def test_a_closing_drawer_keeps_its_whole_face_and_rests_unseen_beside_an_inset_room(shell_ui, side):
    """The closed drawer's clip hides the slice an inset room no longer covers; it waits until the close has run (the
    scrim app.js puts away then), so the drawer going away keeps its ×, icons and version line, with or without an
    inset."""
    sdk = telegram_sdk(fullscreen='grant', insets={'top': 47, 'bottom': 34, 'left': side}, content={'top': 46})
    page = telegram_page(seed_page, shell_ui, 390, 844, sdk)
    boot(page, shell_ui)
    page.wait_for_function("() => document.documentElement.dataset.telegramFullscreen === 'active'")
    page.locator('[data-mobile-nav-toggle]:visible').first.click()
    page.wait_for_function("() => window.__ouroLayers.top() === 'drawer'")
    rest(page)
    closing = page.evaluate(CLOSE_START)
    name = f'drawer-close-start-{side}-{shell_ui["engine"]}'
    shot(page, name)
    page.wait_for_function("() => window.__ouroLayers.size() === 0")
    rest(page)
    rested = {'clip': page.evaluate("getComputedStyle(document.getElementById('primary-sidebar')).clipPath"),
              'showsFrom': page.evaluate(DRAWER_SHOWS_FROM)}
    facts(name, {'closing': closing, 'rested': rested})
    shot(page, f'drawer-rested-{side}-{shell_ui["engine"]}')
    assert not closing['open'] and closing['clip'] == 'none', closing
    assert rested['showsFrom'] >= side - 0.5, f'at rest it never shows beside the inset room: {rested}'
    page.close()


@pytest.mark.parametrize('case', ['refused', 'old-sdk', 'no-method'])
def test_a_fullscreen_telegram_cannot_give_keeps_the_expanded_shell_and_asks_once_at_most(shell_ui, case):
    sdk = telegram_sdk(fullscreen='absent' if case == 'no-method' else 'refuse' if case == 'refused' else 'grant',
                       version='7.10' if case == 'old-sdk' else '9.1')
    page = telegram_page(seed_page, shell_ui, 390, 844, sdk)
    boot(page, shell_ui)
    page.wait_for_function("() => document.documentElement.dataset.telegramFullscreen === 'expanded'")
    page.wait_for_timeout(400)
    calls = page.evaluate(CALLS)
    assert page.evaluate(MODE) == 'expanded', 'a request or a failure is never success'
    assert calls.count('requestFullscreen') == (1 if case == 'refused' else 0), calls
    assert 'expand' in calls and 'ready' in calls
    edges = page.evaluate(EDGES)
    assert edges['app'] == {'left': 0, 'right': 0} and edges['header'] == 5, edges


def test_an_ordinary_browser_without_telegram_is_untouched(shell_ui):
    page = seed_page(shell_ui, 390, 844, telegram=False)
    boot(page, shell_ui)
    page.wait_for_timeout(600)
    assert page.evaluate(MODE) is None
    assert page.evaluate("() => typeof window.Telegram") == 'undefined'
    assert page.evaluate(EDGES)['app'] == {'left': 0, 'right': 0}


PNG = ('data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5E'
       'rkJggg==')
# What stands at the screen's top outside the shell on a phone: the document reader's head and an image scene (Places'
# and a skill's sheets are reader dialogs too), the page's notices, and a dialog whose keyboard is up (it stands at the
# top then, M12).
READER = """async ([kind, png]) => {
    const frame = () => new Promise(res => requestAnimationFrame(() => requestAnimationFrame(res)));
    const top = el => el.getBoundingClientRect().top;
    const {createDocumentReader} = await import('/static/modules/document_reader.js');
    window.__reader ||= createDocumentReader({});
    window.__reader.open(kind === 'image' ? {kind, src: png, filename: 'chart.png', meta: 'PNG'}
        : {kind, reader: {base64: btoa('# Notes\\n\\nSome saved text.')}, filename: 'notes.md', meta: 'Markdown'});
    for (let n = 0; n < 60 && kind === 'image' && !document.querySelector('dialog.document-reader .is-image'); n += 1) await frame();
    await frame();
    const sheet = document.querySelector('dialog.document-reader'), body = getComputedStyle(sheet.querySelector('.document-reader-body'));
    return {close: top(sheet.querySelector('.document-reader-close')), title: top(sheet.querySelector('.document-reader-title')),
        bodyTopPad: parseFloat(body.paddingTop), bodyBottomPad: parseFloat(body.paddingBottom)};
}"""
TOAST = """async () => {
    window.__reader?.close();
    const {showToast} = await import('/static/modules/toast.js');
    showToast('A notice over the room', 'info', {ttl: 0});
    await new Promise(res => requestAnimationFrame(() => requestAnimationFrame(res)));
    // The stack's own top: a new toast still slides in from 8 px lower for 160 ms (style.css toast-in).
    return {toast: document.getElementById('toast-stack').getBoundingClientRect().top,
        headerBottom: document.querySelector('#page-chat .app-page-header').getBoundingClientRect().bottom};
}"""
# The frame setup runs in, where onboarding_overlay.js puts it.
SETUP = """() => {
    const overlay = document.createElement('div');
    overlay.className = 'onboarding-overlay';
    overlay.innerHTML = '<div class="onboarding-overlay-backdrop"></div><div class="onboarding-surface"><iframe class="onboarding-frame"></iframe></div>';
    document.body.append(overlay);
    const frame = overlay.querySelector('iframe').getBoundingClientRect();
    overlay.remove();
    return {top: frame.top, bottom: innerHeight - frame.bottom, width: frame.width};
}"""
DIALOG = """async () => {
    const {openConfirmDialog} = await import('/static/modules/confirm_dialog.js');
    openConfirmDialog({title: 'Rename the file', body: 'A new name for it.', input: true});
    await new Promise(res => requestAnimationFrame(() => requestAnimationFrame(res)));
    document.querySelector('.confirm-dialog [data-confirm-input]').focus();
}"""


@pytest.mark.parametrize('host', ['telegram', 'browser'])
def test_overlays_at_the_top_clear_telegrams_fullscreen_band_and_stay_put_in_a_browser(shell_ui, host):
    """Fullscreen puts Telegram's Close and ⋯ over the WebView's top (safe 47 + content 46 here): a reader's Close under
    them would close the Mini App. The shell's own token (ui.css --inset-top) is env() outside Telegram, so an
    ordinary browser keeps every position it had."""
    if host == 'telegram':
        page = telegram_page(seed_page, shell_ui, 390, 844, telegram_sdk(fullscreen='grant', insets={'top': 47, 'bottom': 34},
                                                              content={'top': 46}))
    else:
        page = seed_page(shell_ui, 390, 844, telegram=False)
        # The same complete history as in telegram_page: no unidentified coverage warning at the corner.
        page.route('**/api/chat/history**', lambda route: route.fulfill(json=history(['A saved reply in a fullscreen room.'] * 3)))
    page.add_init_script(VIEWPORT)
    boot(page, shell_ui)
    page.get_by_text('Beginning of saved history', exact=True).wait_for(state='attached')
    if host == 'telegram':
        page.wait_for_function("() => document.documentElement.dataset.telegramFullscreen === 'active'")
    band, bottom = (93, 34) if host == 'telegram' else (0, 0)
    assert page.evaluate(SETUP) == {'top': band, 'bottom': bottom, 'width': 390}
    name = f'fullscreen-overlays-{host}-{shell_ui["engine"]}'
    measured = {'reader': page.evaluate(READER, ['markdown', PNG])}
    shot(page, f'{name}-reader')
    measured['image'] = page.evaluate(READER, ['image', PNG])
    shot(page, f'{name}-image')
    measured.update(page.evaluate(TOAST))
    shot(page, f'{name}-toast')
    page.evaluate(DIALOG)
    page.evaluate('window.__viewport(420)')
    page.wait_for_function("document.body.classList.contains('keyboard-open')")
    settle(page)
    box = page.locator('.confirm-dialog').bounding_box()
    measured['dialog'] = {'top': box['y'], 'bottom': box['y'] + box['height']}
    facts(name, measured)
    shot(page, f'{name}-dialog-keyboard', {'x': 0, 'y': 0, 'width': 390, 'height': 420})
    reader, image = measured['reader'], measured['image']
    # The heads clear the band by the padding they always had; the bottoms clear the home indicator.
    assert reader['close'] == reader['title'] == band + 8 and reader['bodyBottomPad'] == 24 + bottom, measured
    assert image['close'] == band + 8 and image['bodyTopPad'] == band + 12 and image['bodyBottomPad'] == 16 + bottom, measured
    assert 7 <= measured['toast'] - measured['headerBottom'] <= 9, measured  # one step under the room's bar, in any host
    assert measured['dialog']['top'] >= band + 33 and measured['dialog']['bottom'] <= 420, measured
    page.close()


def test_a_telegram_room_notice_follows_the_shared_row_when_the_room_changes(shell_ui):
    """A mounted notice follows the bar in front: Main's or a Project's shared row, a section's, the open drawer's first row."""
    page = telegram_page(seed_page, shell_ui, 390, 844, telegram_sdk(fullscreen='grant', insets={'top': 47, 'bottom': 34},
                                                          content={'top': 46}))
    boot(page, shell_ui)
    page.wait_for_function("() => document.documentElement.dataset.telegramFullscreen === 'active'")
    page.evaluate(TOAST)
    notice = page.locator('#toast-stack .toast').filter(has_text='A notice over the room')
    stack = page.locator('#toast-stack')
    main_bar = page.locator('#page-chat.active .chat-page-header')
    project_bar = page.locator('.project-panel.open .project-panel-bar')
    logs_bar = page.locator('#page-dashboard.active > .app-page-header')
    drawer_row = page.locator('#primary-sidebar.open .nav-projects-header')
    refused = []

    def refuse(route):
        refused.append(route.request.post_data_json)
        route.fulfill(status=503, json={'error': 'Synthetic write outage'})

    page.route('**/api/projects/gate-0/update', refuse)

    def stack_top():
        return stack.evaluate('(el) => el.getBoundingClientRect().top')

    def clears_bar(bar):
        rest(page)
        box = bar.bounding_box()
        toast_box = notice.bounding_box()
        assert box and toast_box
        assert 7 <= toast_box['y'] - (box['y'] + box['height']) <= 9, (box, toast_box)

    clears_bar(main_bar)
    assert stack_top() == pytest.approx(47 + 46 + 8, abs=1)
    page.keyboard.press('ControlOrMeta+f')
    search = page.locator('#page-chat .chat-find:not([hidden])')
    search.wait_for()
    page.wait_for_function("""() => document.getElementById('toast-stack').getBoundingClientRect().top >=
        document.querySelector('#page-chat .chat-find:not([hidden])')?.getBoundingClientRect().bottom + 7""")
    assert notice.is_visible()
    page.keyboard.press('Escape')
    search.wait_for(state='hidden')
    clears_bar(main_bar)

    open_drawer(page)
    clears_bar(drawer_row)
    page.evaluate('Telegram.WebApp.BackButton.callback()')
    clears_bar(main_bar)

    open_nav(page, 'dashboard')
    page.locator('#page-dashboard [data-dashboard-tab="logs"]').click()
    clears_bar(logs_bar)
    assert page.evaluate(ROW_FIT, 'dashboard')['pressable']

    open_project(page)  # a Project door can also open from a section
    clears_bar(project_bar)
    page.evaluate('window.__tg.insets({top: 29}, {top: 58})')
    settle(page)
    clears_bar(project_bar)
    assert stack_top() == pytest.approx(29 + 58 + 8, abs=1)
    page.evaluate('window.__tg.insets({top: 47}, {top: 0})')
    settle(page)
    # No reported host row: keep the full 44px touch band below the status bar.
    assert stack_top() == pytest.approx(47 + 44 + 8, abs=1)
    clears_bar(project_bar)

    page.evaluate('window.__tg.insets({}, {top: 46})')
    page.evaluate('Telegram.WebApp.BackButton.callback()')
    page.locator('#page-dashboard.active').wait_for()
    clears_bar(logs_bar)
    # A persistent notice can cover the middle of Main's row in the drawer. Click its visible picture instead.
    open_drawer(page)
    clears_bar(drawer_row)
    assert notice.is_visible()
    shot(page, f'telegram-notice-in-drawer-{shell_ui["engine"]}')
    page.locator('#primary-sidebar .nav-row-main .nav-ouro-ava').click()
    page.locator('#page-chat.active').wait_for()
    clears_bar(main_bar)
    notice.locator('.toast-dismiss').click()
    notice.wait_for(state='detached')

    # A Pin of the first Project that was refused says so at once, and a finger still opens that Project beside it.
    open_drawer(page)
    rest(page)
    first = page.locator('.nav-project-item[data-nav-project-id="gate-0"]')
    first.locator('.nav-project-pin').focus()
    page.keyboard.press('Enter')
    failure = page.locator('#toast-stack .toast').filter(has_text='Could not save project pin')
    failure.wait_for()
    rest(page)
    assert refused == [{'pinned': True}] and failure.is_visible()
    shot(page, f'telegram-pin-refused-{shell_ui["engine"]}')
    tap_center(page, first.locator('.nav-project-row'))
    page.wait_for_function("() => window.__ouroLayers.top() === 'project'")
    page.close()


@pytest.mark.parametrize('host', ['telegram', 'browser'])
def test_a_notice_leaves_files_filter_and_settings_search_their_taps_under_the_bar(shell_ui, host):
    """On a phone Files' filter stands under the bar (in fullscreen Telegram over the list itself, the location being in the
    bar), as Settings' search heads its list: a standing notice is below either, and a finger's tap reaches the field."""
    if host == 'telegram':
        page = telegram_page(seed_page, shell_ui, 390, 844, telegram_sdk(fullscreen='grant', insets={'top': 47, 'bottom': 34},
                                                              content={'top': 46}))
    else:
        page = seed_page(shell_ui, 390, 844, telegram=False)
        page.route('**/api/chat/history**', lambda route: route.fulfill(json=history(['A saved reply in a room.'] * 3)))
    page.route('**/api/files/list*', lambda route: route.fulfill(json={
        'root_path': '/home', 'path': '.', 'display_path': '/home', 'parent_path': '.', 'breadcrumb': [{'name': '/home', 'path': '.'}],
        'entries': [{'name': 'notes.md', 'path': 'notes.md', 'type': 'file', 'size': 14}]}))
    boot(page, shell_ui)
    if host == 'telegram':
        page.wait_for_function("() => document.documentElement.dataset.telegramFullscreen === 'active'")
    page.evaluate(TOAST)
    notice = page.locator('#toast-stack .toast')
    seen = {}

    def under(case, place, row):
        settle(page)
        rest(page)
        bar, at = page.locator(f'#page-{place} > .app-page-header').bounding_box(), notice.bounding_box()
        # The lowest row it would cross: in a wide font, as on Linux, Files' switch has a row of its own under the filter.
        rows = [one.bounding_box() for one in (row, *page.locator(f'#page-{place} .files-toolbar .ui-switch-field').all())]
        crossed = [box for box in rows if box and box['x'] < at['x'] + at['width'] and at['x'] < box['x'] + box['width']]
        seen[case] = {'bar': bar['y'] + bar['height'], 'row': max(crossed, key=lambda box: box['y'] + box['height']), 'notice': at}
        shot(page, f'notice-under-{case}-{host}-{shell_ui["engine"]}')

    for place, field in (('files', '#files-search'), ('settings', '#settings-search')):
        open_nav(page, place)
        row = page.locator(f'#page-{place} .ui-search').filter(has=page.locator(field))
        under(place, place, row)
        assert notice.is_visible()
        tap_center(page, row)
        assert page.evaluate('(field) => document.activeElement.matches(field)', field), (place, seen)
        page.evaluate('() => document.activeElement.blur()')
    if host == 'telegram':
        # The filter's node moves between the list and the bar's strip after its registration, and the notice with it.
        open_nav(page, 'files')
        row = page.locator('#page-files .ui-search')
        page.evaluate('window.__tg.exit()')
        page.locator('#page-files .files-band .ui-search').wait_for()
        under('left-fullscreen', 'files', row)
        page.evaluate('window.__tg.enter()')
        page.locator('#page-files .files-toolbar .ui-search').wait_for()
        under('back-in-fullscreen', 'files', row)
        # A word too narrow to reach the filter still keeps off the switch beside it; a wide font needs a wider phone for that.
        page.set_viewport_size({'width': 430, 'height': 844})
        notice.locator('.toast-dismiss').click()
        notice.wait_for(state='detached')
        page.evaluate("async () => { const { showToast } = await import('/static/modules/toast.js'); showToast('Done', 'info', { ttl: 0 }); }")
        notice.wait_for()
        under('switch', 'files', page.locator('#page-files .files-toolbar .ui-switch-field'))
        filter_box = row.bounding_box()
        assert seen['switch']['notice']['x'] > filter_box['x'] + filter_box['width'], ('the case: clear of the filter', seen)
    facts(f'notice-under-rows-{host}-{shell_ui["engine"]}', seen)
    for case, at in seen.items():
        assert at['row']['y'] >= at['bar'] - 1, ('the case: the row stands under the bar', case, seen)
        assert 7 <= at['notice']['y'] - at['row']['y'] - at['row']['height'] <= 9, (case, seen)
    page.close()


# Scrolls the list a field lies in and answers two frames after that scroll has ended (after 2 s where an engine never says so).
SCROLL_LIST = """([field, top]) => new Promise((done) => {
    let list = document.querySelector(field);
    while (!(list.scrollHeight > list.clientHeight + 1 && ['auto', 'scroll'].includes(getComputedStyle(list).overflowY))) list = list.parentElement;
    const ended = () => requestAnimationFrame(() => requestAnimationFrame(() => done(list.scrollTop)));
    list.addEventListener('scrollend', ended, { once: true });
    setTimeout(ended, 2000);
    list.scrollTop = top;
})"""


def test_a_notice_finds_settings_search_again_where_a_scroll_ends(shell_ui):
    """On a phone Settings' search scrolls with its list. Scrolled away, it leaves the notice its place under the bar; back at
    the start it has the notice below it again and takes a tap. The notice is placed where each scroll ends."""
    page = seed_page(shell_ui, 390, 844, telegram=False)
    page.route('**/api/chat/history**', lambda route: route.fulfill(json=history(['A saved reply in a room.'] * 3)))
    boot(page, shell_ui)
    page.evaluate(TOAST)
    open_nav(page, 'settings')
    row = page.locator('#page-settings .ui-search').filter(has=page.locator('#settings-search'))
    seen = {}
    for case, top in (('start', None), ('away', 300), ('back', 0)):
        at = 0 if top is None else page.evaluate(SCROLL_LIST, ['#settings-search', top])
        settle(page)
        rest(page)
        bar, search, notice = (part.bounding_box() for part in (
            page.locator('#page-settings > .app-page-header'), row, page.locator('#toast-stack .toast')))
        seen[case] = {'at': at, 'bar': bar['y'] + bar['height'], 'search': search['y'] + search['height'], 'notice': notice['y']}
    tap_center(page, row)
    taken = page.evaluate("() => document.activeElement.matches('#settings-search')")
    facts(f'notice-after-a-scroll-{shell_ui["engine"]}', seen)
    page.close()
    away = seen['away']
    assert away['at'] > 100 and away['search'] < away['bar'], ('the case: the search has left', seen)
    assert 7 <= away['notice'] - away['bar'] <= 9, ('NOTICE_RETURNS_UNDER_THE_BAR', seen)
    assert all(7 <= at['notice'] - at['search'] <= 9 for at in (seen['start'], seen['back'])), ('NOTICE_BELOW_THE_SEARCH', seen)
    assert taken, seen


def test_a_notice_leaves_an_open_search_its_presses_when_telegrams_edges_arrive_late(shell_ui):
    """Telegram can report its edges after the page opened, with no resize: the status bar with its own row, or the
    status bar alone, which grows only the padding of the room's bar. A standing notice keeps off the search opened
    before them, whose field and × take a real press, and stands under the bar's new end once the search closes."""
    page = telegram_page(seed_page, shell_ui, 390, 844, telegram_sdk(fullscreen='grant', insets={'bottom': 34}, content={'top': 46}))
    boot(page, shell_ui)
    page.wait_for_function("() => document.documentElement.dataset.telegramFullscreen === 'active'")
    page.evaluate(TOAST)
    notice = page.locator('#toast-stack .toast').filter(has_text='A notice over the room')
    search = page.locator('#page-chat .chat-find:not([hidden])')
    report = '([top, row]) => window.__tg.insets({top}, {top: row})'
    for safe, row in ((47, 58), (47, 46)):
        page.evaluate(report, [0, 46])
        settle(page)
        page.keyboard.press('ControlOrMeta+f')
        search.wait_for()
        rest(page)
        page.evaluate(report, [safe, row])
        settle(page)  # the search follows the bar a frame after it grows
        rest(page)
        shot(page, f'telegram-late-insets-search-{safe}-{row}-{shell_ui["engine"]}')
        box, toast_box = search.bounding_box(), notice.bounding_box()
        assert box['y'] == pytest.approx(safe + row + 4, abs=1), (safe, row, box)
        assert 7 <= toast_box['y'] - box['y'] - box['height'] <= 9, ('NOTICE_SEARCH_GAP', safe, row, box, toast_box)
        search.locator('input').click()
        search.locator('.chat-find-close').click()
        search.wait_for(state='hidden')
        rest(page)
        shot(page, f'telegram-late-insets-closed-{safe}-{row}-{shell_ui["engine"]}')
        assert notice.bounding_box()['y'] == pytest.approx(safe + row + 8, abs=1), (safe, row)
    page.close()


def test_late_insets_with_a_message_menu_leave_search_close_pressable(shell_ui):
    """A menu may cover the middle of Search as the host's row grows. Close the menu, then close Search with Update still up."""
    page = telegram_page(seed_page, shell_ui, 390, 844, telegram_sdk(content={'top': 46}, insets={'bottom': 34}))
    page.emulate_media(reduced_motion='reduce')  # no exit animation to incidentally re-place the notice
    notice = offer_update(page)
    transcript = history([f'A saved message about the shared room, number {n}.' for n in range(24)])
    for n, row in enumerate(transcript['messages']):
        row['row_address'] = f'row:1@{row["ts"]}#{n:012x}'
    page.route('**/api/chat/history**', lambda route: route.fulfill(json=transcript))
    boot(page, shell_ui)
    page.wait_for_function("document.documentElement.dataset.telegramFullscreen === 'active'")
    notice.wait_for()
    page.keyboard.press('ControlOrMeta+f')
    search = page.locator('#page-chat .chat-find:not([hidden])')
    search.wait_for()
    settle(page)
    # Open the menu on a real saved bubble in the strip to the left of the notice.
    bubble = page.locator('#chat-messages .chat-bubble').nth(8)
    bubble.evaluate("""el => {
        const r = el.getBoundingClientRect();
        el.closest('#chat-messages').scrollTop += r.top + r.height / 2 - 115;
    }""")
    settle(page)
    assert bubble.evaluate("el => el.contains(document.elementFromPoint(75, 115))")
    page.mouse.click(75, 115, button='right')
    menu = page.get_by_role('menu', name='Message actions')
    menu.wait_for()
    page.evaluate('window.__tg.insets({top: 47}, {top: 58})')
    settle(page)
    name = f'telegram-search-message-menu-{shell_ui["engine"]}'
    shot(page, name)
    s, m = search.bounding_box(), menu.bounding_box()
    close = search.locator('.chat-find-close')
    c = close.bounding_box()
    assert s and m and c, (s, m, c)
    assert s['y'] == pytest.approx(47 + 58 + 4, abs=1), s
    assert m['x'] < s['x'] + s['width'] / 2 < m['x'] + m['width'] < c['x'], (s, m, c)
    assert m['y'] < s['y'] + s['height'] / 2 < m['y'] + m['height'], (s, m)
    # A repaint on Escape could hide a bad placement while the menu is still up.
    assert notice.bounding_box()['y'] >= s['y'] + s['height'], s
    page.keyboard.press('Escape')
    menu.wait_for(state='detached')
    shot(page, f'{name}-dismissed')
    assert search.is_visible() and notice.is_visible()
    tap_center(page, close)
    search.wait_for(state='hidden')
    rest(page)
    assert notice.is_visible() and notice.bounding_box()['y'] == pytest.approx(47 + 58 + 8, abs=1)
    page.close()


def test_a_notice_leaves_retry_pressable_at_the_older_history_edge(shell_ui):
    page = telegram_page(seed_page, shell_ui, 378, 672, telegram_sdk(content={'top': 46}))
    page.add_init_script("localStorage.setItem('ouroboros.theme', 'dark')")
    notice = offer_update(page)
    recent = history([f'Saved message number {n} in this room.' for n in range(20)], start=8)
    recent.update(has_more=True, next_cursor='before:older')
    older = history(['This older message arrived on Retry.'])
    older['page_cursor'] = 'before:older'
    attempts = []

    def read_history(route):
        cursor = parse_qs(urlparse(route.request.url).query).get('cursor')
        if cursor != ['before:older']:
            return route.fulfill(json=recent)
        attempts.append(cursor[0])
        if len(attempts) == 1:
            return route.fulfill(status=503, json={'error': 'History read failed'})
        return route.fulfill(json=older)

    page.route('**/api/chat/history**', read_history)
    boot(page, shell_ui)
    page.wait_for_function("document.documentElement.dataset.telegramFullscreen === 'active'")
    notice.wait_for()
    feed = page.locator('#chat-messages')
    feed.locator('.chat-bubble').first.wait_for()
    feed.get_by_role('button', name='Load more history').wait_for(state='attached')
    feed.evaluate('el => { el.scrollTop = 0; }')
    settle(page)
    # An older gesture can ask for the first page, but only the visible Retry can recover this failure.
    page.mouse.move(60, 280)
    page.mouse.wheel(0, -200)
    retry = feed.get_by_role('button', name='Retry loading messages')
    retry.wait_for()
    note = feed.locator('.chat-load-older > .chat-load-older-note')
    assert note.inner_text() == 'Some saved history could not be loaded.'
    name = f'telegram-notice-history-retry-{shell_ui["engine"]}'

    def edge_layout():
        return notice.evaluate("""toast => {
            const feed = document.getElementById('chat-messages');
            const bar = document.querySelector('#page-chat .chat-page-header');
            const edge = feed.querySelector('.chat-load-older');
            const note = edge.querySelector('.chat-load-older-note'), r = note.getBoundingClientRect();
            return {scroll: feed.scrollTop, top: toast.getBoundingClientRect().top,
                bar: bar.getBoundingClientRect().bottom, feed: feed.getBoundingClientRect().top,
                button: edge.querySelector('.chat-load-older-btn').getBoundingClientRect().toJSON(), note: r.toJSON(),
                noteReached: note.contains(document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2))};
        }""")

    def assert_edge_readable(layout):
        assert layout['scroll'] == pytest.approx(0, abs=1), layout
        assert layout['note']['height'] > 0 and layout['noteReached'], ('NOTICE_RETRY_NOTE', layout)
        assert layout['top'] >= max(layout['button']['bottom'], layout['note']['bottom']), ('NOTICE_RETRY_CLEAR', layout)

    rest(page)
    # The new explanation may have grown the edge while the feed kept the first saved message in place.
    feed.evaluate('el => { el.scrollTop = 0; }')
    rest(page)
    shot(page, name)
    assert_edge_readable(edge_layout())

    # Late Telegram insets move the natural corner. Scroll only far enough to take the edge under that corner,
    # while the Retry is still geometrically inside the feed, so waiting for its full exit would keep the notice low.
    page.evaluate('window.__tg.insets({top: 47}, {top: 46})')
    page.wait_for_function("Math.abs(document.querySelector('#page-chat .chat-page-header').getBoundingClientRect().bottom - 93) <= 1")
    rest(page)
    feed.evaluate('el => { el.scrollTop = 90; }')
    rest(page)
    away = edge_layout()
    shot(page, f'{name}-under-bar')
    assert away['scroll'] == pytest.approx(90, abs=1), away
    natural = away['bar'] + 8
    assert away['feed'] < away['button']['bottom'] <= natural and away['note']['bottom'] <= natural, away
    assert notice.is_visible() and away['top'] == pytest.approx(natural, abs=1), ('NOTICE_RETRY_UNDER_BAR', away)

    feed.evaluate('el => { el.scrollTop = 0; }')
    page.wait_for_function("document.getElementById('chat-messages').scrollTop <= 1")
    rest(page)
    shot(page, f'{name}-returned')
    assert_edge_readable(edge_layout())
    assert attempts == ['before:older'] and notice.is_visible()
    tap_center(page, retry)
    feed.get_by_text('This older message arrived on Retry.').wait_for(state='attached')
    retry.wait_for(state='hidden')
    assert attempts == ['before:older', 'before:older'] and notice.is_visible()
    rest(page)
    shot(page, f'{name}-recovered')
    page.close()


def test_update_clears_the_history_explanation_after_a_held_swipe(shell_ui):
    page = telegram_page(seed_page, shell_ui, 378, 672, telegram_sdk(content={'top': 46}))
    page.emulate_media(reduced_motion='reduce')
    notice = offer_update(page)
    recent = history([f'Saved message {n} for a held swipe.' for n in range(20)], start=8)
    addresses = [f'row:1@{row["ts"].replace("Z", "+00:00")}#{n:012x}' for n, row in enumerate(recent['messages'], 1)]
    for row, address in zip(recent['messages'], addresses):
        row['row_address'] = address
    recent.update(has_more=True, next_cursor='before:held')
    reads = []

    def read_history(route):
        query = parse_qs(urlparse(route.request.url).query)
        if 'around' in query:
            reads.append(('around', query['around'][0]))
            return route.fulfill(status=503, json={'error': 'History source unavailable',
                                                   'reason_code': 'history_source_unavailable'})
        if 'cursor' in query:
            reads.append(('cursor', query['cursor'][0]))
            return route.fulfill(status=409, json={'error': 'history_view_changed', 'reason_code': 'history_view_changed'})
        return route.fulfill(json=recent)

    page.route('**/api/chat/history**', read_history)
    boot(page, shell_ui)
    page.wait_for_function("document.documentElement.dataset.telegramFullscreen === 'active'")
    notice.wait_for()
    feed = page.locator('#chat-messages')
    feed.locator('.chat-bubble').first.wait_for()
    feed.get_by_role('button', name='Load more history').wait_for(state='attached')
    feed.evaluate('el => { el.scrollTop = 5; }')
    rest(page)
    assert not reads and feed.evaluate('el => el.scrollTop') == pytest.approx(5, abs=1)
    # Playwright touch input only exposes tap on both engines. Supply the gesture events and the resulting real
    # feed position separately; the application still performs the request, paint and deferred scroll write.
    feed.evaluate("""el => {
        const rect = el.getBoundingClientRect();
        for (const [type, dy] of [['touchstart', 0], ['touchmove', 30]]) {
            const event = new Event(type, { bubbles: true });
            Object.defineProperty(event, 'touches', { value: [{ clientX: rect.left + 60, clientY: rect.top + 220 + dy }] });
            el.dispatchEvent(event);
        }
    }""")
    retry = feed.get_by_role('button', name='Retry loading messages')
    note = feed.locator('.chat-load-older > .chat-load-older-note')
    retry.wait_for()
    assert note.inner_text() == 'Some saved history could not be loaded.'
    assert reads == [('cursor', 'before:held'), ('around', addresses[0])], reads
    held = feed.evaluate("el => [el.scrollTop, parseFloat(el.style.getPropertyValue('--feed-owed')) || 0]")
    name = f'telegram-update-held-history-{shell_ui["engine"]}'
    shot(page, f'{name}-held')
    assert abs(held[0] - 5) <= 1 and held[1] < -5, ('NOTICE_RETRY_DEFERRED', held, reads)

    def edge_layout():
        return notice.evaluate("""toast => {
            const feed = document.getElementById('chat-messages');
            const note = feed.querySelector('.chat-load-older-note'), r = note.getBoundingClientRect();
            return { scroll: feed.scrollTop, note: r.toJSON(), toastTop: toast.getBoundingClientRect().top,
                button: feed.querySelector('.chat-load-older-btn').getBoundingClientRect().toJSON(),
                reached: note.contains(document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2)) };
        }""")

    feed.evaluate("el => el.dispatchEvent(new Event('touchend', { bubbles: true }))")
    page.wait_for_function("""held => { const el = document.getElementById('chat-messages');
        return !el.style.getPropertyValue('--feed-owed') && el.scrollTop > held; }""", arg=held[0])
    paid = edge_layout()
    assert paid['scroll'] == pytest.approx(held[0] - held[1], abs=1), ('NOTICE_RETRY_PAID', held, paid)
    # pay trades the drawn offset for real scroll. The notice must already reserve the projected end at scrollTop=0,
    # even though the explanation's current box has moved out of that place.
    projected_note_end = paid['note']['bottom'] + paid['scroll']
    assert paid['note']['height'] > 0 and paid['toastTop'] >= projected_note_end - 0.5, (
        'NOTICE_RETRY_AFTER_PAID_SCROLL', 'before return', held, paid, projected_note_end)
    # No Home command or unrelated repaint between the scroll and this measurement.
    feed.evaluate("""async el => { for (let steps = 0; steps < 20 && el.scrollTop > 0; steps++) {
        el.scrollBy(0, -Math.min(5, el.scrollTop)); await new Promise(requestAnimationFrame);
    } }""")
    rest(page)
    layout = edge_layout()
    shot(page, f'{name}-returned')
    assert layout['scroll'] == 0 and layout['note']['height'] > 0, layout
    assert layout['reached'] and layout['toastTop'] >= max(layout['button']['bottom'], layout['note']['bottom']) - 0.5, (
        'NOTICE_RETRY_AFTER_PAID_SCROLL', 'returned', layout, held, paid)
    assert notice.is_visible() and len(reads) == 2, reads
    with page.expect_response(lambda response: 'around=' in response.url):
        tap_center(page, retry)
    assert reads == [('cursor', 'before:held'), ('around', addresses[0]), ('around', addresses[0])], reads
    assert notice.is_visible()
    page.close()


@pytest.mark.parametrize('tall', [False, True], ids=['update', 'tall-notice'])
def test_a_notice_leaves_a_silent_computers_check_its_press_in_a_telegram_project(shell_ui, tall):
    """A computer that stops answering is said in flow right under the Project's bar, where the update notice already
    stands. The notice keeps off that line, its Check takes a real press, and once the computer answers the notice is
    back at its small gap under the bar. A longer result still scrolls and dismisses in the shorter Project."""
    width, height = (320, 568) if tall else (390, 844)
    page = telegram_page(seed_page, shell_ui, width, height, telegram_sdk(insets={'top': 47, 'bottom': 34}, content={'top': 46}))
    session = {'run_id': 'run-1', 'invocation_id': 'inv-1', 'computer': 'vps', 'policy': 'stop', 'confirmed': False,
               'unreachable_since': 1_793_000_000, 'files_waiting': []}

    def connections(route):
        if route.request.method == 'POST':  # the pressed Check finds the computer again
            session['unreachable_since'] = None
            return route.fulfill(json={'name': 'vps', 'ok': True})
        return route.fulfill(json={'stop_ledger_read': True, 'this_computer': 'This Mac', 'connections': [],
                                   'panic': [], 'places': [], 'sessions': [session]})

    page.route('**/api/engine-connections**', connections)
    notice = (page.locator('#toast-stack .toast').filter(has_text='確認') if tall else offer_update(page))
    boot(page, shell_ui)
    page.wait_for_function("() => document.documentElement.dataset.telegramFullscreen === 'active'")
    if not tall:
        notice.wait_for()
    open_project(page)
    page.locator('.project-panel.open .chat-bubble').first.wait_for()  # its history is in: the next row is live
    page.evaluate("row => window.__ouroWs.emit('chat', row)", {
        'type': 'chat', 'chat_id': 100, 'task_id': 'root-1', 'role': 'assistant', 'is_progress': True, 'narration': False,
        'content': 'Read 2 files.', 'ts': '2026-11-03T17:05:00+00:00',
        'delegated_activity': {'run_id': 'run-1', 'after_seq': 0, 'through_seq': 2, 'parts': [], 'gaps': [],
                               'source': {'kind': 'run_events', 'read_through': 2},
                               'technical': {'count': 2, 'labels': [['Read', 2]], 'seqs': [[1, 2]]}}})
    outage = page.locator('.project-panel.open .remote-outage')
    outage.wait_for()
    if tall:
        # A long plain result uses the real toast host, without a shorter Update taking its first slot.
        page.evaluate("""async text => {
            const {showToast} = await import('/static/modules/toast.js');
            showToast(text, 'info', {ttl: 0, translate: false});
        }""", '確認' * 150)
    rest(page)
    name = f'telegram-project-outage-{shell_ui["engine"]}' + ('-tall' if tall else '')
    shot(page, name)
    assert notice.is_visible(), 'the notice has room for its first line and dismissal'
    box, toast_box = outage.bounding_box(), notice.bounding_box()
    assert toast_box['y'] >= box['y'] + box['height'], ('NOTICE_OUTAGE_GAP', box, toast_box)
    check = outage.get_by_role('button', name='Check')
    if tall:
        check.click(trial=True)
        stack = page.get_by_role('region', name='Scrollable notices')
        words = notice.locator('.toast-words').bounding_box()
        page.mouse.move(words['x'] + words['width'] / 2, words['y'] + 16)
        page.mouse.wheel(0, 1000)
        page.wait_for_function("""() => { const s = document.getElementById('toast-stack');
            return s.scrollTop > 0 && s.scrollTop >= s.scrollHeight - s.clientHeight - 1; }""")
        settle(page)
        shot(page, f'{name}-scrolled')
        check.click(trial=True)
        tap_center(page, notice.locator('.toast-dismiss'))
        notice.wait_for(state='detached')
        assert outage.is_visible() and not stack.is_visible()
    with page.expect_request(lambda request: request.method == 'POST' and request.url.endswith('/vps/check')):
        check.click()
    outage.wait_for(state='detached')
    rest(page)
    shot(page, f'telegram-project-recovered-{shell_ui["engine"]}' + ('-tall' if tall else ''))
    if not tall:
        assert notice.bounding_box()['y'] == pytest.approx(47 + 46 + 8, abs=1)
    page.close()


SHEET = """() => { const r = document.querySelector('dialog.document-reader').getBoundingClientRect();
    return {top: r.top, bottom: r.bottom}; }"""


def test_a_docked_telegram_reader_and_dialog_stand_below_the_top_band(shell_ui):
    """A tablet (or a landscape phone) docks: the reader is a centred panel, not a full sheet. In fullscreen it stands
    below Telegram's band (safe 24 + content 46 here) with the panel's own margin, and a dialog and the notices keep
    clear of the band too; nothing else moves (ui.css --inset-top is env() outside Telegram)."""
    page = telegram_page(seed_page, shell_ui, 1024, 768, telegram_sdk(fullscreen='grant', insets={'top': 24, 'bottom': 20},
                                                           content={'top': 46}))
    boot(page, shell_ui)
    page.wait_for_function("() => document.documentElement.dataset.telegramFullscreen === 'active'")
    assert page.locator('html').get_attribute('data-layout') == 'docked'
    band = 70
    name = f'fullscreen-overlays-docked-{shell_ui["engine"]}'
    measured = {'reader': {**page.evaluate(READER, ['markdown', PNG]), **page.evaluate(SHEET)}}
    shot(page, f'{name}-reader')
    measured.update(page.evaluate(TOAST))
    page.evaluate(DIALOG)
    box = page.locator('.confirm-dialog').bounding_box()
    measured['dialog'] = {'top': box['y'], 'bottom': box['y'] + box['height']}
    facts(name, measured)
    shot(page, f'{name}-dialog')
    reader = measured['reader']
    assert reader['top'] == band + 24 and reader['bottom'] == 768 - 24, measured  # centred in what the band leaves
    assert 7 <= measured['toast'] - measured['headerBottom'] <= 9 and measured['headerBottom'] > band, measured
    assert measured['dialog']['top'] >= band, measured
    page.close()


@pytest.mark.parametrize('case', ['stamped-late', 'unstamped-telegram', 'unstamped-browser'])
def test_a_late_sdk_binds_only_on_telegram_launch_data(shell_ui, case):
    """The sidecar's stamp waits for a late SDK; a selected interface's own SDK tag waits too, but binds only when
    Telegram's launch data arrives, never because the script exists (an ordinary browser loads it as well)."""
    sdk = telegram_sdk(fullscreen='grant', late_ms=1500, init_data='' if case == 'unstamped-browser' else 'phone-fixture')
    page = telegram_page(seed_page, shell_ui, 390, 844, sdk, stamp=case == 'stamped-late', script_tag=case != 'stamped-late')
    boot(page, shell_ui)
    page.wait_for_function('() => window.__tg.installedAt != null', timeout=5000)
    if case == 'unstamped-browser':
        page.wait_for_timeout(1500)  # six polls past the SDK's arrival
        assert page.evaluate(MODE) is None
        assert page.evaluate(CALLS) == [], 'an ordinary browser that loads the script gets no Telegram calls'
        return
    page.wait_for_function("() => document.documentElement.dataset.telegramFullscreen === 'active'", timeout=5000)
    timing = page.evaluate('() => ({installed: window.__tg.installedAt, bound: window.__tg.boundAt})')
    assert timing['bound'] >= timing['installed'], f'nothing binds before the SDK is there: {timing}'
    calls = page.evaluate(CALLS)
    assert calls.count('requestFullscreen') == 1 and calls.count('ready') == 1, calls


@pytest.mark.parametrize('width,height', [(844, 390), (1024, 768)], ids=['phone-landscape', 'tablet'])
def test_a_docked_telegram_shell_keeps_its_sides_and_puts_the_top_inside_its_bars(shell_ui, width, height):
    insets = {'left': 47, 'right': 47, 'bottom': 21} if width == 844 else {'top': 24, 'bottom': 20}
    content = {} if width == 844 else {'top': 46}
    page = telegram_page(seed_page, shell_ui, width, height, telegram_sdk(fullscreen='grant', insets=insets, content=content))
    boot(page, shell_ui)
    page.wait_for_function("() => document.documentElement.dataset.telegramFullscreen === 'active'")
    assert page.locator('html').get_attribute('data-layout') == 'docked'
    edges = page.evaluate(EDGES)
    top = insets.get('top', 0) + content.get('top', 0)
    assert edges['app'] == {'left': insets.get('left', 0), 'right': insets.get('right', 0)}, edges
    assert edges['header'] == 10 + top and edges['sidebarHead'] == 16 + top and edges['sideways'] <= 0, edges
    open_project(page)
    rest(page)
    edges['projectOpen'] = page.evaluate(EDGES)
    assert edges['projectOpen']['projectBar'] == 10 + top, edges
    facts(f'telegram-docked-edges-{width}x{height}-{shell_ui["engine"]}', edges)
    shot(page, f'telegram-docked-{width}x{height}-{shell_ui["engine"]}')


SIDE_TOAST = """async () => {
    const {showToast} = await import('/static/modules/toast.js');
    showToast('A notice long enough to take the widest a page notice may be, so both of its edges are the ones its '
        + 'place and its width keep from the screen and from Telegram\\'s sides.', 'info', {ttl: 0});
    await new Promise(res => requestAnimationFrame(() => requestAnimationFrame(res)));
    const r = document.querySelector('#toast-stack .toast').getBoundingClientRect();
    return {left: r.left, right: innerWidth - r.right, width: r.width};
}"""


@pytest.mark.parametrize('width,side', [(844, 47), (480, 59)], ids=['landscape', 'narrow'])
def test_page_notices_keep_their_margin_inside_telegrams_side_insets(shell_ui, width, side):
    """Astra R2: the page's notices kept 18 px from the screen's right edge, inside a fullscreen Telegram's side inset
    (a landscape notch). They keep it from the inset, and a notice as wide as it may be keeps its left edge out of the
    other inset too (the narrow window: a right-only shift would push it 35 px into the left one)."""
    page = telegram_page(seed_page, shell_ui, width, 390, telegram_sdk(fullscreen='grant',
                                                            insets={'left': side, 'right': side, 'bottom': 21}))
    boot(page, shell_ui)
    page.wait_for_function("() => document.documentElement.dataset.telegramFullscreen === 'active'")
    measured = page.evaluate(SIDE_TOAST)
    name = f'notice-side-insets-{width}-{shell_ui["engine"]}'
    facts(name, measured)
    shot(page, name)
    assert measured['right'] >= side + 18 - 0.5 and measured['left'] >= side - 0.5, measured
    page.close()


@pytest.mark.parametrize('direction', ['ltr', 'rtl'])
@pytest.mark.parametrize('insets', [{'left': 59, 'right': 0}, {'left': 0, 'right': 59}], ids=['notch-left', 'notch-right'])
def test_page_notices_keep_each_sides_own_inset_in_either_direction(shell_ui, direction, insets):
    """A rotated phone has one side's inset and none on the other. The stack stands at the room's top corner (the right
    in a left-to-right interface, the left in a right-to-left one) and keeps 18 px from that side's own inset; the far
    edge stays out of the other side's inset."""
    page = telegram_page(seed_page, shell_ui, 844, 390, telegram_sdk(fullscreen='grant', insets={**insets, 'bottom': 21}))
    boot(page, shell_ui)
    page.wait_for_function("() => document.documentElement.dataset.telegramFullscreen === 'active'")
    page.evaluate("dir => { document.documentElement.dir = dir; }", direction)
    measured = page.evaluate(SIDE_TOAST)
    facts(f'notice-asymmetric-{direction}-{insets["left"]}-{insets["right"]}-{shell_ui["engine"]}', measured)
    near, far = ('right', 'left') if direction == 'ltr' else ('left', 'right')
    assert measured[near] >= insets[near] + 18 - 0.5 and measured[far] >= insets[far] - 0.5, (direction, insets, measured)
    page.close()


# Each visible command of Extensions (the rows of its list, which the tabs were, and the actions that end the band of
# the open page), and what a press at its centre reaches.
PRESSES = """() => [...document.querySelectorAll('#page-skills [data-extensions-open], #page-skills > .app-page-header .app-page-toolbar button')]
    .filter(n => n.getClientRects().length).map(n => { const r = n.getBoundingClientRect();
        const hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
        return {name: (n.querySelector('.section-row-title') || n).textContent.trim(), reached: n === hit || n.contains(hit),
                top: r.top, left: r.left, right: r.right, within: r.left >= 0 && r.right <= innerWidth}; })"""


@pytest.mark.parametrize('root', [16, 24])
def test_a_telegram_sections_tabs_stay_pressable_beside_every_action_that_left_the_row(shell_ui, root):
    """Grok r2: at 320 px Skills' Update (prepended into its toolbar) and Refresh stood over the third tab, so Sources
    could not be pressed. Extensions (#3921) has no tabs: a phone shows its list alone, and the Skills row opens the page
    whose band ends with Update and Refresh, on the line under the name below Telegram's row. A press at the centre of
    each row, then of each action, reaches that control inside the screen, at either root size."""
    sdk = telegram_sdk(fullscreen='grant', insets={'top': 13}, content={'top': 46})
    page = telegram_page(seed_page, shell_ui, 320, 700, sdk)
    page.route('**/api/extensions', lambda route: route.fulfill(json={'skills': [
        {'name': f'update-{i}', 'description': 'Test update', 'enabled': True, 'loaded': True,
         'review_status': 'pass', 'review_gate': 'pass', 'install': {'basis': 'trusted', 'source': {'id': 'official'},
         'release': {'version': '1'}, 'update_available': {'digest': str(i) * 64, 'version': '2'}}} for i in (1, 2)],
        'live': {}}))
    page.add_init_script(f"document.addEventListener('DOMContentLoaded', () => {{ document.documentElement.style.fontSize = '{root}px'; }})")
    boot(page, shell_ui)
    page.wait_for_function("() => document.documentElement.dataset.telegramFullscreen === 'active'")
    open_nav(page, 'skills')
    skills_row = page.locator('#page-skills [data-extensions-open="installed"]')
    skills_row.wait_for()
    rest(page)
    rows = page.evaluate(PRESSES)
    shot(page, f'telegram-extensions-list-320-{root}-{shell_ui["engine"]}')
    skills_row.click()  # one column: the list stands first; the Skills row opens the page that holds Update and Refresh
    page.locator('#skills-update-all').wait_for()
    rest(page)
    actions = page.evaluate(PRESSES)
    name_bottom = page.evaluate("() => document.querySelector('#page-skills [data-extensions-lead-name]').getBoundingClientRect().bottom")
    shot(page, f'telegram-skills-header-320-{root}-{shell_ui["engine"]}')
    facts(f'telegram-extensions-presses-320-{root}-{shell_ui["engine"]}',
          {'list': rows, 'page': actions, 'nameBottom': name_bottom})
    assert [p['name'] for p in rows] == ['Skills', 'MCP servers', 'Browse', 'Sources'], rows
    assert [p['name'] for p in actions] == ['Update 2', 'Refresh'], actions
    assert all(p['reached'] and p['within'] for p in rows + actions), (rows, actions)
    assert all(p['top'] >= name_bottom for p in actions), f'an action starts on the line under the name: {name_bottom}, {actions}'



# What a section's band paints as a title or a Back: the place's name, a page's name, the shell's return.
BAND_WORDS = """() => {
    const page = document.querySelector('#content > .page.active');
    const shown = (el) => { const r = el.getBoundingClientRect(), s = getComputedStyle(el);
        return r.width > 1 && r.height > 1 && s.visibility !== 'hidden' && s.clipPath !== 'inset(50%)'; };
    const header = page.querySelector(':scope > .app-page-header');
    return {page: page.id, titles: [...header.querySelectorAll('.app-page-title, .app-page-lead-title')].filter(shown)
        .map((el) => el.textContent.trim()), backs: [...header.querySelectorAll('[data-shell-back]')].filter(shown).length,
        telegramBack: document.documentElement.dataset.telegramBack || null,
        // Under the band: the first visible row of the list and the first visible content of the page, each measured
        // from the band's bottom, and whether both columns show side by side.
        below: page.id === 'page-dashboard' ? (() => {
            const first = (sel) => [...page.querySelectorAll(sel)].find((el) => el.getClientRects().length && el.getBoundingClientRect().height > 0);
            const row = first('.section-rail .section-row'), body = first('.dashboard-panel:not([hidden]) > *');
            const rail = page.querySelector('.section-rail').getBoundingClientRect(), pane = page.querySelector('.dashboard-panel:not([hidden])')?.getBoundingClientRect();
            const bottom = header.getBoundingClientRect().bottom;
            return {row: row ? row.getBoundingClientRect().top - bottom : null, content: body ? body.getBoundingClientRect().top - bottom : null,
                twoColumns: Boolean(pane && rail.width > 0 && pane.width > 0 && rail.right <= pane.left + 1)};
        })() : null};
}"""


def test_a_telegram_tablet_band_shows_one_title_and_telegrams_back_alone(shell_ui):
    """Places that say their own name on a desk (owner 27.11.2026: Circles, Widgets, Dashboard over its list) and a page
    reached by a jump, whose return names Settings on a desk: in Telegram's fullscreen on a tablet (the docked layout)
    the host's one title slot holds one title, and Telegram's Back is the only Back."""
    page = telegram_page(seed_page, shell_ui, 1024, 768, telegram_sdk(fullscreen='grant', insets={'top': 24, 'bottom': 20},
                                                           content={'top': 46}))
    boot(page, shell_ui)
    page.wait_for_function("() => document.documentElement.dataset.telegramFullscreen === 'active'")
    assert page.locator('html').get_attribute('data-layout') == 'docked'
    seen = {}
    for name in ('circles', 'widgets', 'dashboard', 'settings'):
        open_nav(page, name)
        rest(page)
        seen[name] = page.evaluate(BAND_WORDS)
    # A Dashboard page other than Activity, the one it opens on, chosen from its list.
    open_nav(page, 'dashboard')
    page.locator('#page-dashboard [data-dashboard-tab="logs"]').click()
    rest(page)
    seen['dashboard-logs'] = page.evaluate(BAND_WORDS)
    open_nav(page, 'settings')
    rest(page)
    # A jump from Settings into Dashboard › Costs: the return is owed, Telegram draws its Back.
    page.evaluate("() => window.dispatchEvent(new CustomEvent('ouro:open-dashboard', { detail: { tab: 'costs' } }))")
    page.wait_for_function("() => document.querySelector('#page-dashboard.active > .app-page-header[data-return]')")
    rest(page)
    seen['jump'] = page.evaluate(BAND_WORDS)
    facts(f'telegram-tablet-band-words-{shell_ui["engine"]}', seen)
    shot(page, f'telegram-tablet-jump-{shell_ui["engine"]}')
    for name, band in seen.items():
        assert band['backs'] == 0, (name, seen)
        # Exactly one where the place says its name or a page is shown; never two anywhere.
        exact = name in ('circles', 'widgets', 'dashboard', 'dashboard-logs', 'jump')
        assert (len(band['titles']) == 1) if exact else (len(band['titles']) <= 1), (name, seen)
    assert seen['jump']['telegramBack'] == 'back' and seen['jump']['titles'] == ['Costs'], seen
    # A wider tablet holds the Dashboard's two panes in the docked layout: one title, and no void under the band.
    page.set_viewport_size({'width': 1366, 'height': 1024})
    open_nav(page, 'dashboard')
    page.locator('#page-dashboard [data-dashboard-tab="activity"]').click()
    rest(page)
    wide = page.evaluate(BAND_WORDS)
    facts(f'telegram-wide-tablet-dashboard-{shell_ui["engine"]}', wide)
    assert len(wide['titles']) == 1 and wide['backs'] == 0 and wide['below']['twoColumns'], wide
    # Each column's first visible row starts within a step or two of the band, never under it, never after a void.
    assert -0.5 <= wide['below']['row'] <= 40 and -0.5 <= wide['below']['content'] <= 40, wide


# Telegram's shared row holding a page's name and its one action, as drawn: the name's ink (clipped at its box, where an
# ellipsis ends it), the action's box, whether the action stands in the host's row or on the line under it, and whether
# a press at the action's centre reaches it.
ROW_FIT = """(page) => {
    const header = document.querySelector(`#page-${page} > .app-page-header`);
    const drawn = (el) => { const r = el.getBoundingClientRect(); return el.getClientRects().length && r.width > 0 && r.height > 0; };
    const name = [...header.querySelectorAll('.app-page-title, .app-page-lead-title')].find(drawn);
    const action = [...header.querySelectorAll(':scope > .app-page-toolbar > button:last-child, .logs-clear-list, .costs-refresh')].find(drawn);
    if (!name || !action) return {name: name?.textContent || null, action: action?.textContent || null};
    const n = name.getBoundingClientRect(), a = action.getBoundingClientRect(), range = document.createRange();
    range.selectNodeContents(name);
    const at = document.elementFromPoint(a.left + a.width / 2, a.top + a.height / 2);
    return {name: name.textContent.trim(), label: action.textContent.trim(), width: innerWidth,
        ink: Math.min(range.getBoundingClientRect().right, n.right), nameBox: [n.left, n.top, n.right, n.bottom],
        actionBox: [a.left, a.top, a.right, a.bottom], gap: parseFloat(getComputedStyle(header).columnGap),
        pressable: action === at || action.contains(at)};
}"""
# The interface in another language, as an install's translation memory paints it (web/modules/i18n.js applyPayload).
GERMAN = """async () => { (await import('/static/modules/i18n.js')).applyPayload({language: 'de', english: false, revision: 1, entries: {
    Costs: {text: 'Ausgaben'}, Refresh: {text: 'Aktualisieren'}, Logs: {text: 'Protokolle'}, Clear: {text: 'Leeren'}}}); }"""


@pytest.mark.parametrize('width', [390, 416, 430])
def test_a_telegram_rows_name_ends_before_its_action_as_drawn_or_the_action_takes_the_line_under_it(shell_ui, width):
    """Owner decision 27.11.2026 (#4373 item 3) put Costs' Refresh in its header, Telegram's shared row on a phone, where
    a translated "Aktualisieren" covered the end of "Ausgaben" at 416 and 430 px while the row reserved a fixed 96 px for
    any page's action (review A1). The row is fitted to its action as drawn: the name's ink ends a gap before the action,
    or, where the row cannot hold the name beside it, the action takes the line under the name. Logs' Clear shares the
    row. English and translated, at 390, 416 and 430 px: a press at the action's centre reaches it."""
    page = telegram_page(seed_page, shell_ui, width, 844, telegram_sdk(fullscreen='grant', insets={'top': 47}, content={'top': 46}))
    boot(page, shell_ui)
    page.wait_for_function("() => document.documentElement.dataset.telegramFullscreen === 'active'")
    seen = {}
    for language in ('en', 'de'):
        if language == 'de':
            page.evaluate(GERMAN)
        for tab in ('costs', 'logs'):
            open_nav(page, 'dashboard')
            page.locator(f'#page-dashboard [data-dashboard-tab="{tab}"]').click()
            rest(page)
            settle(page)  # the row is fitted on the frame after its action is drawn
            seen[f'{tab}-{language}'] = fit = page.evaluate(ROW_FIT, 'dashboard')
            shot(page, f'telegram-row-{tab}-{language}-{width}-{shell_ui["engine"]}', clip={'x': 0, 'y': 0, 'width': width, 'height': 200})
        # Costs is one page that Settings' row opens under Settings too (live_pages.js): its Refresh stands in that
        # band, and Telegram's row is fitted to it there as under the Dashboard.
        page.evaluate("() => window.__ouroSettings.open('costs', { map: true })")
        page.locator('#page-settings [data-settings-page="costs"] > .dashboard-body').wait_for(state='visible')
        rest(page)
        settle(page)
        seen[f'settings-costs-{language}'] = page.evaluate(ROW_FIT, 'settings')
        shot(page, f'telegram-row-settings-costs-{language}-{width}-{shell_ui["engine"]}', clip={'x': 0, 'y': 0, 'width': width, 'height': 200})
    facts(f'telegram-row-fit-{width}-{shell_ui["engine"]}', seen)
    for key, fit in seen.items():
        assert fit.get('ink') is not None, (key, fit)
        name_top, name_bottom, (_, top, _, bottom) = fit['nameBox'][1], fit['nameBox'][3], fit['actionBox']
        if top < name_bottom - 0.5:  # beside the name, in the host's row
            assert abs((top + bottom) / 2 - (name_top + name_bottom) / 2) < 1, (key, fit)
            assert fit['ink'] <= fit['actionBox'][0] - fit['gap'] + 0.5, (key, 'the name ends a gap before the action', fit)
        assert fit['pressable'], (key, fit)
    assert seen['costs-de']['label'] == 'Aktualisieren' and seen['costs-de']['name'] == 'Ausgaben', seen
    # Both placements happen: an inverted or over-tight fit (the action always under the name, or always in the row)
    # passes every check above (review delta of 02.12.2026).
    beside = {key: fit['actionBox'][1] < fit['nameBox'][3] - 0.5 for key, fit in seen.items()}
    for language in ('en', 'de'):
        under, here = seen[f'settings-costs-{language}'], seen[f'costs-{language}']
        assert (under['name'], under['label'], beside[f'settings-costs-{language}']) == (here['name'], here['label'], beside[f'costs-{language}']), \
            ('the same name, action and placement under either list', under, here)
    if width == 430:
        assert beside['costs-en'], ('English Refresh fits beside "Costs" in the row', seen['costs-en'])
    if width == 416:
        assert not beside['costs-de'], ('"Aktualisieren" takes the line under "Ausgaben"', seen['costs-de'])
