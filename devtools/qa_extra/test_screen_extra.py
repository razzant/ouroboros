import asyncio, json, os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from playwright.sync_api import expect
from tests.settings_browser_helpers import open_settings
from tests.test_history_continuity_browser import _width_only_clamp
from tests import test_shell_interactions_browser as shell

shell_ui = shell.shell_ui
subscription_ui = shell.subscription_ui
from tests.test_task_done_durable_vs_transport import _run
from qa_room import room
import pytest

pytestmark = pytest.mark.ui_browser


def frame(ui, node, label):
    node.screenshot(path=str(Path(os.environ['OUROBOROS_UI_EVIDENCE_DIR']) /
                             f'{label}-{ui["engine"]}.png'), animations='disabled')


def witness_refused_reread(ui):
    """The decision on a refused passive re-read: the open page keeps the last reliable offer of its own channel
    beside the refusal, the rows agree, and a channel change extinguishes the old version. Synthetic wire only."""
    import re
    from tests.test_update_description_browser import _open_serving_socket

    offer_version = '7.14.0'
    offer_words = '7.13.2 → 7.14.0'                  # updateTarget(): the offer as the row and the hint name it
    # This node's `ui` (test_dashboard_settings_browser.py) carries no engine; it sets the observer's own variable,
    # which record() requires to equal the engine it observes. No default: a missing name is a failure.
    engine = os.environ['OUROBOROS_UI_BROWSER_ENGINE']
    page = ui['new_page'](viewport={'width': 1360, 'height': 740}, service_workers='block')
    sockets, writes = [], []
    stamp = '2026-11-29T17:00:00Z'
    offered = {'update_channel': 'stable', 'current_version': '7.13.2', 'latest_version': offer_version,
               'available': True, 'safe_to_apply': True, 'check_ok': True, 'checked_at': stamp, 'warnings': []}
    # A factory channel (ouroboros/update_channels.py): stable, qa, development.
    other = {'update_channel': 'development', 'current_version': '7.13.2', 'available': False, 'checked_at': None,
             'check_ok': None, 'warnings': ['official_status_requires_check']}
    state = {'status': offered, 'tag': 'offer', 'refuse': False}

    def connect(socket):
        sockets.append(socket)
        _open_serving_socket(socket)

    def serve(route):
        if route.request.method != 'GET':
            return guard(route)
        if state['refuse']:
            route.fulfill(status=502, json={'error': 'Bad gateway'})
        else:
            route.fulfill(json=state['status'], headers={'x-qa-update-read': state['tag']})

    def guard(route):
        # Every write this page can send about an update (check, apply, describe), its Restart (/api/command),
        # Restore and Promote (/api/git/*) and a channel save (/api/settings): recorded and aborted here, before
        # any other handler, so none reaches a service, and the scene fails below. Reads go on to their handlers.
        if route.request.method == 'GET':
            route.fallback()
        else:
            writes.append(f'{route.request.method} {route.request.url}')
            route.abort()

    page.route_web_socket('**/ws', connect)
    # Playwright tries the newest matching route first: the status route below answers its GETs and hands any other
    # method to the guard; every other matching request meets the guard before any older handler or the network.
    page.route(re.compile(r'/api/(update/|command(\?|$)|git/(rollback|promote)(\?|$)|settings(\?|$))'), guard)
    page.route('**/api/update/status', serve)
    page.add_init_script("""{
        const json = Response.prototype.json;
        window.qaUpdateReads = Object.create(null);
        Response.prototype.json = async function (...args) {
            const body = await json.apply(this, args);
            const tag = this.headers.get('x-qa-update-read');
            if (tag) window.qaUpdateReads[tag] = (window.qaUpdateReads[tag] || 0) + 1;
            return body;
        };
    }""")

    def observed(tag):
        page.wait_for_function('(tag) => window.qaUpdateReads[tag] > 0', arg=tag)
        page.evaluate('() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))')

    def nav(name):
        page.locator(f'[data-nav-page="{name}"]').click()
        page.locator(f'#page-{name}.active').wait_for()

    updates = page.locator('[data-dashboard-tab="updates"]')
    costs = page.locator('[data-dashboard-tab="costs"]')
    row = updates.locator('[data-dashboard-answer]')
    panel = page.locator('#dashboard-panel-updates')
    summary = panel.locator('#updates-summary')
    hint = panel.locator('#updates-hint')
    foot = page.locator('.sidebar-foot-meta')
    pill = foot.locator('#update-pill')
    checker = foot.locator('#nav-version-check')

    primary = panel.locator('#btn-update-primary')

    def reopen_refused(action, label):
        # Closed -> open: the page's own passive read is refused (the 502 must arrive), and the page must then offer
        # exactly the headline's action for its verdict (headlineAction), never Update, keep Replace off
        # (statusReadFailed) and show no Restore.
        state['refuse'] = True
        costs.click()
        with page.expect_response(lambda res: res.url.endswith('/api/update/status') and res.status == 502):
            updates.click()
        expect(primary).to_be_visible()
        expect(primary).to_have_attribute('data-action', action)
        expect(primary).to_have_text(label)
        expect(panel.locator('#btn-update-replace:enabled')).to_have_count(0)
        expect(panel.locator('#updates-attempt-restore')).to_be_hidden()
        # The refusal itself stays in the record: the page's Details report the failed read.
        expect(panel.locator('#updates-facts')).to_contain_text('status_error:')

    def menu_names(version, present):
        # What the menu shows of the update: only nodes actually rendered (no hidden ancestor, no visibility:hidden),
        # as their text, their names (aria-label, aria-labelledby) and their tooltips. The hidden capsule keeps the
        # stale title of its last offer (update_status.js renderPill), so it must not count.
        page.wait_for_function('''([version, present]) => {
            const foot = document.querySelector('.sidebar-foot-meta');
            const shown = (n) => n.getClientRects().length > 0 && getComputedStyle(n).visibility !== 'hidden';
            if (!foot || !shown(foot)) return false;
            const words = [foot.innerText];
            for (const n of [foot, ...foot.querySelectorAll('*')].filter(shown)) {
                words.push(n.getAttribute('title'), n.getAttribute('aria-label'));
                for (const id of (n.getAttribute('aria-labelledby') || '').split(/\\s+/).filter(Boolean)) {
                    words.push(document.getElementById(id)?.textContent);
                }
            }
            return words.filter(Boolean).join(' ').includes(version) === present;
        }''', arg=[version, present])

    try:
        page.goto(ui['url'] + '/')
        observed('offer')
        expect(foot).to_be_visible()                          # 1360 px: the docked sidebar, not a closed drawer
        expect(pill).to_be_visible()                          # the menu's own control for an offer
        expect(pill).to_have_attribute('title', f'Update {offer_words}')
        expect(checker).to_be_hidden()                        # the capsule stands in the check's place
        menu_names(offer_version, True)
        nav('dashboard')
        costs.click()
        expect(row).to_have_text(offer_words)                 # the offer was read: the closed row names it

        reopen_refused('check', 'Check again')               # status_unavailable: a plain check, not a describing one
        expect(summary).to_have_text('Could not refresh update status.')
        expect(hint).to_be_visible()                          # the last reliable offer of this channel, beside it
        expect(hint).to_have_text(re.compile(r'^Last confirmed( [^:]+)?: ' + re.escape(offer_words) + '$'))
        expect(row).to_have_text('Could not refresh update status')   # the row beside the page agrees with it
        frame({'engine': engine}, page.locator('#page-dashboard'), 'updates-refused-open')

        costs.click()                                         # closed again: the last known offer of its own channel
        expect(row).to_have_text(offer_words)
        expect(pill).to_be_visible()                          # a refusal the page met does not touch the menu
        menu_names(offer_version, True)

        state.update(status=other, tag='development', refuse=False)  # the channel changed: the old version goes out
        sockets[-1].send(json.dumps({'type': 'update_progress_changed'}))
        observed('development')
        expect(row).to_have_text('Not checked')               # the new channel's own reading, settled
        expect(pill).to_be_hidden()
        expect(checker).to_be_visible()                       # the menu now offers the check of the new channel
        menu_names(offer_version, False)

        # 'unknown' is a describing check (DESCRIBING_CHECKS) and this channel has no letter or task: Check and describe.
        reopen_refused('describe', 'Check and describe')
        expect(summary).to_have_text('Update status is unknown.')    # no last confirmed reading of this channel
        expect(hint).to_have_text('Run a check to get the official status.')
        expect(row).to_have_text('Update status is unknown')
        expect(panel).not_to_contain_text(offer_version, use_inner_text=True)   # nothing shown names the old offer
        menu_names(offer_version, False)
        costs.click()
        expect(row).to_have_text('Not checked')
        assert not writes, f'nothing here may check, install, replace, restore, restart or save: {writes}'
    finally:
        page.close()


def witness_closed_updates(ui):
    """More orders in the existing Updates node, over the same browser and real SPA."""
    from tests.test_update_description_browser import _open_serving_socket

    witness_refused_reread(ui)   # a separate page first: the scene below stays last for the observer's end frame
    page = ui['new_page'](viewport={'width': 1360, 'height': 740}, service_workers='block')
    sockets, held = [], []
    defer = False
    stamp = '2026-11-29T17:00:00Z'
    unchecked = {'update_channel': 'stable', 'current_version': '7.13.2', 'available': False,
                 'checked_at': None, 'check_ok': None, 'warnings': ['official_status_requires_check'],
                 'letter': {'request': {'task_id': 'fixture-letter', 'status': 'requested'}}}
    failed = {**unchecked, 'check_ok': False, 'warnings': ['Fixture channel is unavailable']}
    progress = {'operation_id': 'fixture-install', 'generation': 'fixture-boot', 'current_generation': True,
                'started_at': stamp, 'stage_started_at': stamp, 'stage': 'checking'}
    ready = {**unchecked, 'update_progress': {**progress, 'active': False, 'result': 'restart_required'}}
    earlier = {**unchecked, 'update_progress': {**progress, 'active': True}}
    status, label = unchecked, 'boot'

    def connect(socket):
        sockets.append(socket)
        _open_serving_socket(socket)

    def serve(route):
        nonlocal defer
        if defer:
            defer = False
            held.append(route)  # Main's header read requested before the first check
        else:
            route.fulfill(json=status, headers={'x-qa-update-read': label})

    page.route_web_socket('**/ws', connect)
    page.route('**/api/update/status', serve)
    page.route('**/api/update/check', lambda route: route.fulfill(json=failed))
    # A tagged body is evidence of the exact response *read by the client*. Do not replace fetch,
    # synthesize app callbacks or treat an HTTP response event alone as a completed repaint.
    page.add_init_script("""{
        const json = Response.prototype.json;
        window.qaUpdateReads = Object.create(null);
        Response.prototype.json = async function (...args) {
            const body = await json.apply(this, args);
            const tag = this.headers.get('x-qa-update-read');
            if (tag) window.qaUpdateReads[tag] = (window.qaUpdateReads[tag] || 0) + 1;
            return body;
        };
    }""")

    def observed(tag):
        page.wait_for_function('(tag) => window.qaUpdateReads[tag] > 0', arg=tag)
        page.evaluate('() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))')

    def nav(name):
        page.locator(f'[data-nav-page="{name}"]').click()
        page.locator(f'#page-{name}.active').wait_for()

    updates = page.locator('[data-dashboard-tab="updates"]')
    costs = page.locator('[data-dashboard-tab="costs"]')
    row = updates.locator('[data-dashboard-answer]')
    panel = page.locator('#dashboard-panel-updates')
    page.goto(ui['url'] + '/')
    observed('boot')
    nav('dashboard')
    costs.click()
    expect(row).to_have_text('Not checked')
    defer = True
    with page.expect_request(lambda req: req.url.endswith('/api/update/status') and req.method == 'GET'):
        nav('chat')
    nav('dashboard')
    updates.click()
    assert len(held) == 1, 'the pre-check header GET must be held independently of the Updates pane'
    check = panel.locator('#btn-update-primary[data-action="check"]')
    with page.expect_response(lambda res: res.url.endswith('/api/update/check') and res.request.method == 'POST') as reply:
        check.click()
    assert reply.value.json() == failed
    expect(panel.locator('#updates-summary')).to_have_text('Could not check the official update channel.')
    costs.click()
    expect(panel).to_be_hidden()
    expect(row).to_have_text('Could not check')
    held.pop().fulfill(json=unchecked, headers={'x-qa-update-read': 'before-check'})
    observed('before-check')
    expect(row).to_have_text('Could not check')

    cue = json.dumps({'type': 'update_progress_changed'})
    status, label = ready, 'ready'
    sockets[-1].send(cue)
    observed('ready')
    expected = 'The update needs a restart that could not be requested automatically'
    expect(row).to_have_text(expected)
    status, label = earlier, 'older-active'
    sockets[-1].send(cue)
    observed('older-active')
    expect(panel).to_be_hidden()
    expect(row).to_have_text(expected)


def test_width_only(shell_ui):
    # Выбирать только [webkit]; штатный Chromium-узел уже в исходных 21.
    _width_only_clamp(shell_ui)


def test_limit_fields(shell_ui):
    ui = shell_ui
    keys = [('computer/advanced', 'OUROBOROS_MAX_WORKERS', 'Tasks at once'),
            ('agents', 'OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT', 'At once, for one task')]
    ui['settings'].update({key: '' for _, key, _ in keys})
    p = ui['new_page'](viewport={'width': 320, 'height': 740}, service_workers='block')
    try:
        room(ui, p, [])
        for path, key, label in keys:
            level = open_settings(p, path, key)
            row = level.locator(f'[data-setting-row="{key}"]')
            field = row.get_by_role('textbox', name=label, exact=True)
            button = row.get_by_role('button', name='No limit', exact=True)
            expect(field).to_be_visible()
            expect(field).to_have_value('')
            assert field.get_attribute('placeholder') is None
            expect(button).to_have_count(1)
            expect(button).to_be_visible()
            expect(button).to_have_attribute('aria-pressed', 'true')
            field.focus()
            p.keyboard.press('Alt+Tab' if ui['engine'] == 'webkit' else 'Tab')
            expect(button).to_be_focused()
            frame(ui, row, key)
    finally:
        p.close()


def test_long_model(shell_ui):
    ui = shell_ui
    word = 'notebook-' + 'extended-' * 12 + 'preview'
    ui['settings']['OUROBOROS_MODEL'] = word
    p = ui['new_page'](viewport={'width': 320, 'height': 820}, has_touch=True,
                       is_mobile=True, service_workers='block')
    p.route('**/api/state*', lambda r: r.fulfill(json={
        'supervisor_ready': True, 'active_chat_activities': [], 'projects': [],
        'main_route': {'model': word, 'use_local': False}}))
    try:
        room(ui, p, [])
        row = p.locator('#page-chat .chat-toolbar-row')
        expect(row.locator('#chat-model-mode .chat-capsule-value')).to_have_text(word)
        for width in (320, 360):
            p.set_viewport_size({'width': width, 'height': 820})
            measurements = []
            for hidden in (False, True, False):
                # Не удалять кнопку: :has(> .chat-scroll-bottom-btn) оставляет тот же резерв.
                # display:none — только сравнительное измерение. Первый и последний кадры штатные.
                got = row.evaluate('''async (r, hidden) => {
                    const a=r.querySelector(':scope > .chat-scroll-bottom-btn');
                    if (hidden) a.style.setProperty('display','none','important');
                    else a.style.removeProperty('display');
                    dispatchEvent(new Event('resize'));
                    await new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done)));
                    const s=getComputedStyle(r), v=r.querySelector('#chat-model-mode .chat-capsule-value');
                    const b=[...r.children].filter(n=>n!==a && !n.hasAttribute('data-composer-chips'))
                        .map(n=>n.getBoundingClientRect()).filter(b=>b.width>0 && b.height>0);
                    return {viewport:innerWidth, room:r.clientWidth, pads:[s.paddingLeft,s.paddingRight],
                        gap:parseFloat(s.columnGap), cap:parseFloat(r.style.getPropertyValue('--capsule-value-cap')),
                        mode:r.dataset.ownerCompact, absolute:getComputedStyle(a).position==='absolute',
                        arrowBox:!!a.getClientRects().length, value:v.getBoundingClientRect().width,
                        clipped:v.scrollWidth>v.clientWidth+1,
                        line:b.length>1 && Math.max(...b.map(x=>x.top))<Math.min(...b.map(x=>x.bottom)),
                        fits:b.every(x=>x.left>=-1 && x.right<=innerWidth+1) && document.documentElement.scrollWidth<=innerWidth+1};
                }''', hidden)
                assert got['viewport'] == width and got['gap'] > 0 and got['absolute'], got
                assert got['arrowBox'] == (not hidden), got
                assert got['mode'] == 'values' and got['cap'] > 0 and got['clipped'], got
                assert got['value'] > 0 and got['line'] and got['fits'], got
                measurements.append(got)
            normal, control, restored = measurements
            print('G42_CAP', ui['engine'], width, json.dumps(measurements))
            assert normal == restored, measurements
            for k in ('room', 'pads', 'gap', 'cap'):
                assert normal[k] == control[k], (k, measurements)
            assert abs(normal['value'] - control['value']) <= 1, measurements
            frame(ui, row, f'composer-{width}')
    finally:
        p.close()

TIMEOUT = 'The provider reported a server timeout.'
FILTER = "The provider's content filter stopped this request."
RAW = 'Fixture detail for the provider record only.'
PART = 'The first notebook page was saved.'
CASES = [('sample-late', 1, 'server_timeout', '', TIMEOUT),
         ('sample-part', 2, 'content_filter', PART, FILTER),
         ('sample-other', 1, '', 'Ordinary failure preview.', '')]


def candidate_wire(root, mp):
    from supervisor import message_bus as bus
    from ouroboros.gateway.history import make_chat_history_endpoint
    live, logs = [], []
    bridge = bus.LocalChatBridge()
    bridge._broadcast_fn = live.append
    mp.setattr(bus, 'DATA_DIR', root)
    mp.setattr(bus, 'load_state', lambda: {'owner_id': 1})
    mp.setattr(bus, '_BRIDGE', bridge)
    mp.setattr(bus, 'publish_event', lambda *_: None)
    for tid, n, cause, report, phrase in CASES:
        owner = {'task_id': tid, 'task_attempt': n}
        _, pushed, _ = _run(root, tid, 1, deliver=bus.send_with_budget,
            running={'_attempt': n, '_execution_owner': owner},
            stored={'status':'failed', 'result':report, 'execution_owner':owner, 'task_attempt':n,
                    'reason_code':'provider_unavailable', 'terminal_provider_cause':cause,
                    'terminal_provider_notice':f'⚠️ {phrase}\n{RAW}' if cause=='server_timeout' else RAW})
        logs.extend(e for e in pushed if e.get('type') == 'task_done')
    resp = asyncio.run(make_chat_history_endpoint(root)(SimpleNamespace(query_params={'limit':'20'})))
    history = json.loads(resp.body)['messages']
    def notices(seq):
        return [r for r in seq if r.get('system_type') == 'subagent_terminal_notice']
    for seq in (notices(live), notices(history)):
        for tid, n, _, _, phrase in CASES:
            [r] = [r for r in seq if r['task_id'] == tid]
            assert r['task_attempt'] == n
            assert (r.get('completion_notice', {}).get('provider_incident') or '') == phrase
            assert RAW not in json.dumps(r)
    return notices(live), logs, history


def test_collapsed_failure(shell_ui, tmp_path, monkeypatch):
    ui = shell_ui
    with ThreadPoolExecutor(max_workers=1) as pool:
        live, logs, history = pool.submit(candidate_wire, tmp_path/'rows', monkeypatch).result()
    parent = {'chat_id':1, 'task_id':'root-9', 'role':'assistant', 'is_progress':True,
              'narration':True, 'text':'Check the notebooks.', 'ts':'2026-07-01T12:00:00Z',
              'history_id':'progress:900000'}
    for mode in ('live', 'reopened'):
        p = ui['new_page'](service_workers='block')
        try:
            sockets = room(ui, p, [parent] if mode=='live' else [parent, *history])
            root = p.locator('.chat-live-card[data-task-id="root-9"]')
            expect(root).to_be_visible()
            if mode == 'live':
                for f in live: sockets[-1].send(json.dumps(f))
                for e in logs: sockets[-1].send(json.dumps({'type':'log','data':e,'chat_id':1}))
            if root.get_attribute('data-expanded') != '1':
                root.locator(':scope > [data-live-summary-button] [data-live-disclosure]').click()
            for tid, _, _, _, phrase in CASES:
                child = root.locator(f'.chat-live-card[data-parent-task-id="root-9"][data-task-id="{tid}"]')
                head = child.locator(':scope > [data-live-summary-button]')
                toggle = head.locator('[data-live-disclosure]')
                expect(child).to_be_visible()
                expect(head.locator('[data-live-phase]')).to_have_text('Failed')
                if child.get_attribute('data-expanded') == '1': toggle.click()
                expect(child).to_have_attribute('data-expanded','0')
                expect(toggle).to_have_attribute('aria-expanded','false')
                if phrase:
                    lead = head.locator('[data-live-activity]')
                    expect(lead).to_be_visible()
                    expect(lead).to_contain_text(phrase.rstrip('.'))
                for other in (TIMEOUT, FILTER):
                    if other != phrase: expect(head).not_to_contain_text(other.rstrip('.'))
                expect(head).not_to_contain_text(RAW)
                frame(ui, child, f'failed-{mode}-{tid}')
                if tid == 'sample-part':
                    toggle.click()
                    timeline = child.locator(':scope > [data-live-timeline]')
                    reason_row = timeline.locator(':scope > .chat-live-line.error').filter(has_text=FILTER)
                    expect(reason_row).to_have_count(1)
                    reveal = reason_row.locator(':scope > [data-live-line-toggle]')
                    expect(reveal).to_have_attribute('aria-expanded', 'false')
                    reveal.click(timeout=4000)
                    expect(reveal).to_have_attribute('aria-expanded', 'true')
                    body = reason_row.locator(':scope > .chat-live-line-body')
                    expect(body).to_contain_text(PART)
                    expect(body).to_contain_text(FILTER)
                    expect(body).not_to_contain_text(RAW)
        finally:
            p.close()
