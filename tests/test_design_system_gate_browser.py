"""P11 integration gate: new shell geometry, all pages/tabs, Settings' home and pages, and real touch scrolling.

No xfails: the L3 branch intentionally exposes L1 shell failures until integration.
Uses the existing static-server/API fixture; never starts the runtime or reads live data.
Synthetic CDP touch is browser evidence, not a claim about an iPhone Telegram WebView.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.parse import urlparse

import pytest

from tests import test_subscription_setup_browser as setup_browser
from tests._shared import answer_projects
from tests.settings_browser_helpers import HOME, walk_settings

subscription_ui = setup_browser.subscription_ui
pytestmark = [pytest.mark.ui_browser]
WEB = Path(__file__).resolve().parents[1] / 'web'
VIEWPORTS = [
    (320, 640, False), (360, 844, False), (390, 844, False), (390, 780, True),
    (719, 844, False), (720, 844, False), (721, 844, False),
    (1280, 860, False), (1280, 600, False), (844, 320, False),
]
# Each row carries the time the list orders by, as the server's always does: gate-0 newest, so the list is this order.
PROJECTS = [dict(id=f'gate-{i}', name=f'Project {i}: a descriptive project name', chat_id=100+i, lifecycle='active',
                 visible_revision=0, last_message_at=f'2026-11-01T00:{59 - i:02d}:00+00:00') for i in range(30)]
TG_STUB = """(() => {
    const listeners = new Map();
    const button = () => ({isVisible:false, show(){this.isVisible=true}, hide(){this.isVisible=false},
        onClick(fn){this.callback=fn}, offClick(){this.callback=null}});
    window.Telegram = {WebApp: {version:'9.1', platform:'ios', initData:'gate-fixture',
        colorScheme:'light', themeParams:{}, isExpanded:true,
        viewportHeight:innerHeight, viewportStableHeight:innerHeight,
        safeAreaInset:{top:0,bottom:0,left:0,right:0}, contentSafeAreaInset:{top:0,bottom:0,left:0,right:0},
        BackButton:button(), SettingsButton:button(), ready(){}, expand(){},
        isVersionAtLeast(){return true}, disableVerticalSwipes(){}, enableVerticalSwipes(){},
        setHeaderColor(){}, setBackgroundColor(){}, setBottomBarColor(){}, hideKeyboard(){},
        onEvent(name,fn){listeners.set(name,fn)}, offEvent(name){listeners.delete(name)},
        HapticFeedback:{impactOccurred(){}}, openLink(){}}};
})()"""

# What a person sees: a box with a size that nothing hides (an ancestor invisible or transparent, or a closed
# <details> other than at its summary: an engine may keep layout boxes for a closed <details>' content).
SHOWN = """e => {
        if (!e.getClientRects().length || !e.getBoundingClientRect().width ||
            !e.getBoundingClientRect().height || e.closest('[hidden], [inert]')) return false;
        for (let p=e; p; p=p.parentElement) {
            const s=getComputedStyle(p);
            if (s.visibility === 'hidden' || s.opacity === '0') return false;
            if (p.matches('details:not([open])') && !p.querySelector(':scope > summary')?.contains(e)) return false;
        }
        return true;
    }"""

# Deliberate wide content owns a local scroller. Never exempt a page scroll body
# merely because it happens to contain a table or pre somewhere below it.
MEASURE = """root => {
    const shown = """ + SHOWN + """;
    const name = e => e.tagName.toLowerCase() + (e.id ? '#' + e.id : '') +
        [...e.classList].slice(0,3).map(c=>'.'+c).join('');
    // [data-scroll-x] marks the product's own sideways strips (drawer_drag.js SIDEWAYS_SELECTOR: Skills' filters and
    // categories on a phone), which scroll inside themselves with a fade like a tab strip.
    const local = e => e.matches('.app-tab-strip, [data-scroll-x], pre, .md-table-wrap, .widget-table-wrap, ' +
        '.files-preview-content, .files-editor');
    const overflow = [], small = [], headers = [];
    const scope = document.querySelector(root);
    const doc = document.scrollingElement;
    // The 44px rule is a touch rule: it applies when the pointer is coarse, and it measures the HIT area, not the
    // box. A control passes when its centre ±21px (clipped to the viewport) lands on it or on something inside it
    // (an invisible hit extension counts); otherwise its box is reported. A control the loop finds where a finger
    // cannot meet it (below the fold, clipped by its own scroller, or with its reach under a bar such as the Save bar)
    // is brought to the middle of its scroller first, where a finger would meet it, and judged there.
    const coarse = matchMedia('(pointer: coarse)').matches;
    const hits = (e, r) => {
        const clampX = x => Math.min(Math.max(x, 0), innerWidth - 1);
        const clampY = y => Math.min(Math.max(y, 0), innerHeight - 1);
        const reached = box => {
            const cx = box.left + box.width / 2, cy = box.top + box.height / 2;
            return [[cx - 21, cy], [cx + 21, cy], [cx, cy - 21], [cx, cy + 21]].every(([x, y]) => {
                const t = document.elementFromPoint(clampX(x), clampY(y));
                return Boolean(t) && (t === e || e.contains(t));
            });
        };
        if (reached(r)) return true;
        e.scrollIntoView({block: 'center', inline: 'nearest'});
        return reached(e.getBoundingClientRect());
    };
    if (doc.scrollWidth > doc.clientWidth + 1)
        overflow.push({node:'document.scrollingElement',extra:doc.scrollWidth-doc.clientWidth});
    for (const e of [scope, ...scope.querySelectorAll('*')].filter(shown)) {
        const s = getComputedStyle(e), r = e.getBoundingClientRect();
        // A page body scrolls sideways only when it CAN scroll (overflow-x auto/scroll); a clipping container
        // (overflow: hidden) with a clipped child, such as a closed Effort strip, is not a page scroll.
        const pageBody = ['auto','scroll'].includes(s.overflowX) &&
            (e.matches('.page, .skills-scroll, .widgets-scroll, .files-list, .dashboard-panel') ||
             ['auto','scroll'].includes(s.overflowY));
        if (pageBody && !local(e) && e.scrollWidth > e.clientWidth + 1)
            overflow.push({node:name(e),extra:e.scrollWidth-e.clientWidth});
        if (local(e) && (r.left < -1 || r.right > innerWidth + 1))
            overflow.push({node:name(e),outside:[r.left,r.right]});
        if (coarse && e.matches('button, a[href], summary, select') &&
            (r.width < 43.9 || r.height < 43.9) && !hits(e, r))
            small.push({node:name(e),label:(e.getAttribute('aria-label') || e.textContent).trim().slice(0,65),
                width:Math.round(r.width*10)/10,height:Math.round(r.height*10)/10});
        if (e.matches('.app-page-header')) {
            // A narrow Skills column lends its tabs one line under the header, as the Logs rail can have.
            const skillsBelow = e.closest('#page-skills') && s.gridTemplateAreas.includes('"tabs tabs"');
            const rail = e.querySelector(skillsBelow ? '.app-tab-strip' : '.logs-kinds'), rb = rail?.getBoundingClientRect();
            const secondLine = rb?.height && rb.top >= r.top + 28;
            const gap = secondLine ? parseFloat(getComputedStyle(skillsBelow ? e : rail.closest('.section-lead-page')).rowGap) || 0 : 0;
            const margin = secondLine ? parseFloat(getComputedStyle(rail).marginBottom) || 0 : 0;
            const height = r.height - (secondLine ? rb.height + gap + margin : 0);
            const docked = document.documentElement.dataset.layout === 'docked';
            // A phone's page row stands 18px below a browser's top, a room's bar at its own (DESIGN "Page header").
            const band = docked && !e.closest('#page-chat') ? (coarse ? 80 : 66) : e.closest('#page-chat') ? 56 : 67;
            if (height > band + .1)
                headers.push({node:name(e),height:Math.round(height*10)/10});
            if (secondLine && new Set([...rail.children].filter(shown).map(n=>Math.round(n.getBoundingClientRect().top))).size > 1)
                headers.push({node:name(rail),wrapped:true});
        }
    }
    return {overflow, small, headers};
}"""


@pytest.fixture(params=['webkit', 'chromium'])
def gate_ui(request, monkeypatch):
    monkeypatch.setenv('OUROBOROS_UI_BROWSER_ENGINE', request.param)
    ui = request.getfixturevalue('subscription_ui')
    ui['engine'] = request.param
    return ui


# Logs' recent history, its four reads (logs.js backfillRecentLogs): a task's event makes its Tasks card and a tool call
# of no task stands alone under Tools (log_events.js isGroupedTaskEvent / categorizeLogEvent), so All counts two.
LOGS_HISTORY = {'events': [{'ts': '2026-11-01T00:00:00Z', 'type': 'task_received', 'task_id': 'gate-task'}],
                'tools': [{'ts': '2026-11-01T00:00:01Z', 'type': 'tool_call', 'tool': 'repo_read'}],
                'progress': [], 'supervisor': []}
# Logs once every history read has answered whole: no status line, and All says LOGS_HISTORY's count.
LOGS_READ = """() => document.querySelector('.logs-history-status')?.hidden
    && document.querySelector('#log-filters [data-log-kind=""] .filter-count')?.textContent === '2'"""


def answer_logs_history(page):
    """Logs' four history reads answered from LOGS_HISTORY. seed_page leaves them to the fixture, whose `{}` the page
    takes for a failed read; a route a test adds later answers before these."""
    def answer(rows):
        return lambda route: route.fulfill(json={'entries': rows})
    for name, rows in LOGS_HISTORY.items():
        page.route(f'**/api/logs/{name}*', answer(rows))


def seed_page(ui, width, height, telegram=False, touch=None):
    # A narrow page is a phone (touch); a wide one is a desk unless the test drives a finger itself.
    page = ui['new_page'](viewport={'width': width, 'height': height}, has_touch=width < 720 if touch is None else touch)
    page.set_default_timeout(10_000)
    origin = urlparse(ui['url']).netloc
    page.route('**/*', lambda r: r.fallback() if urlparse(r.request.url).netloc == origin else r.abort())
    if telegram:
        page.add_init_script(TG_STUB)
        # Put the host flag on the real document before any app script runs.
        html = (WEB / 'index.html').read_text(encoding='utf-8').replace('<html', '<html data-ouroboros-host="telegram"', 1)
        html = html.replace('<head>', '<head>' + setup_browser.PREVIEW_META, 1)
        page.route(ui['url'] + '/', lambda r: r.fulfill(content_type='text/html', body=html))
    payloads = {
        '/api/projects': {'projects': PROJECTS},
        '/api/state': {'sha': '', 'supervisor_ready': True, 'active_chat_activities': [], 'projects': PROJECTS,
                       'project_chat_ids': [p['chat_id'] for p in PROJECTS]},
        '/api/files/list*': {'path': '.', 'parent_path': '.', 'entries': [
            {'name': 'project_notes_with_a_long_descriptive_name.md', 'path': 'notes.md', 'type': 'file', 'size': 50}]},
        '/api/extensions': {'skills': [dict(name='gate_skill', description='An installed skill with access details.',
            enabled=True, loaded=True, review_status='pass', review_gate='pass', source='self_authored',
            requested_keys=['EXAMPLE_SERVICE_TOKEN'], granted_keys=['EXAMPLE_SERVICE_TOKEN'], tools=['gate_tool'])],
            'ui_tabs': [dict(skill='gate_skill', tab_id='gate-widget', title='Gate widget', render={
                'kind':'declarative', 'schema_version':1, 'components':[
                    {'type':'metric','label':'Processed','value':'42'},
                    {'type':'callout','text':'A widget uses the same contained card on every screen.'}]} )],
            'live': {'settings_sections': [dict(skill='gate_skill', section_id='config', key='gate_skill:config',
                title='Gate skill settings', render={'components': [{'type': 'form', 'id': 'form', 'route': 'settings',
                    'submit_label': 'Save', 'fields': [
                        {'name': 'address', 'label': 'A service address with a long descriptive label', 'type': 'text'},
                        {'name': 'mode', 'label': 'Mode', 'type': 'select', 'default': 'safe',
                         'options': [{'label': 'Safe', 'value': 'safe'}, {'label': 'Fast', 'value': 'fast'}]}]}]})]}},
        '/api/tasks?queue_only=1': {'tasks': []}, '/api/schedules': {'schedules': []},
        '/api/cost-breakdown': {'total_calls': 4, 'accounting': {
            'settled_usd':25, 'confirmed_usd':25, 'estimated_usd':0, 'reserved_usd':0,
            'unresolved_upper_bound_usd':0, 'unknown_unmetered':0, 'limit_usd':100, 'cost_final':True},
            'by_model': {'long_model_identifier_' * 12: {'cost':25, 'calls':4}}},
    }
    payloads['/api/widgets'] = {'ui_tabs': payloads['/api/extensions'].pop('ui_tabs')}
    def response(body):
        return lambda route: route.fulfill(json=body)
    for path, body in payloads.items():
        page.route('**' + path, response(body))
    page.route('**/api/projects?id=*', lambda route: answer_projects(route, PROJECTS))  # a reference's own read
    return page


def settle(page):
    page.evaluate('() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))')


# The shell at rest (shell_motion.js): no room still leaving and no animation or transition running that ends (the
# moving marks' wave loops for good). A place picked in the phone drawer changes inside the room card over a beat and
# the drawer's close, so what a test reads next is read once that motion is over.
AT_REST = """() => !document.querySelector('[data-leaving]') && document.getAnimations().every((a) =>
    a.playState !== 'running' || a.effect?.getComputedTiming?.().iterations === Infinity)"""


def rest(page, timeout=5000):
    page.wait_for_function(AT_REST, timeout=timeout)
    settle(page)


def nav_pages(page):
    # The one registry of places (web/modules/pages.js): a new page is gated here with no further edit. A place behind a
    # door (zone `door`: Extensions, owner 24.11) has no row of its own and is reached through that door (open_nav).
    places = page.evaluate("async () => (await import('/static/modules/pages.js')).PAGES.map(p => [p.id, p.door || ''])")
    rows = page.locator('[data-nav-page]').evaluate_all('rows => rows.map(e=>e.dataset.navPage)')
    assert sorted(id for id, door in places if not door) == sorted(rows), f'registry {places} and rendered rows {rows} disagree'
    return [id for id, _door in places]


def open_nav(page, name):
    door = page.evaluate("async (name) => (await import('/static/modules/pages.js')).pageById(name)?.door || ''", name)
    if door:
        # A place behind a door is opened as a person opens it (Extensions: Settings → Connections → Extensions): the
        # place that holds the door, its list back in view where one column shows a page, then the door's row.
        open_nav(page, door)
        opener = page.locator(f'#page-{door} [data-settings-open="page:{name}"]').first
        while not opener.is_visible():
            if page.locator('html').get_attribute('data-telegram-back') == 'back':
                page.evaluate('Telegram.WebApp.BackButton.callback()')
                rest(page)
                continue
            back = page.locator(f'#page-{door} .app-page-header .shell-back:visible').first
            if not back.count():
                break
            back.click()
            rest(page)
        opener.click()
        page.locator(f'#page-{name}').wait_for(state='visible')
        rest(page)
        return
    row = page.locator(f'[data-nav-page="{name}"]')
    toggle = page.locator('[data-mobile-nav-toggle]:visible').first
    # A one-column section page has Back in place of Places. Return through its real header controls.
    if page.locator('html').get_attribute('data-layout') == 'stack':
        while not toggle.count():
            if page.locator('html').get_attribute('data-telegram-back') == 'back':
                page.evaluate('Telegram.WebApp.BackButton.callback()')
                rest(page)
                continue
            back = page.locator('.page.active .app-page-header .shell-back:visible').first
            if not back.count():
                break
            back.click()
            rest(page)
    drawer = bool(toggle.count())
    if drawer and toggle.get_attribute('aria-expanded') != 'true':
        toggle.click()
    row.click()
    page.locator(f'#page-{name}').wait_for(state='visible')
    rest(page)


def sidebar_metrics(page):
    side = page.locator('#primary-sidebar')
    toggle = page.locator('[data-mobile-nav-toggle]:visible').first
    if toggle.count() and toggle.get_attribute('aria-expanded') != 'true':
        toggle.click()
    settle(page)
    return side.evaluate("""side => [side, ...side.querySelectorAll('*')].filter(e => {
        const s = getComputedStyle(e);
        return e.getClientRects().length && ['auto','scroll'].includes(s.overflowY) &&
            e.scrollHeight > e.clientHeight + 1;
    }).map(e=>({node:e.id || e.className,client:e.clientHeight,scroll:e.scrollHeight}))""")


def save_evidence(tmp_path, name, facts):
    root = Path(os.environ.get('OUROBOROS_UI_EVIDENCE_DIR', str(tmp_path)))
    root.mkdir(parents=True, exist_ok=True)
    path = root / f'{name}.json'
    path.write_text(json.dumps(facts, indent=2), encoding='utf-8')
    return path


@pytest.mark.parametrize('width,height,telegram', VIEWPORTS,
    ids=[f'{w}x{h}' + ('-telegram' if tg else '') for w,h,tg in VIEWPORTS])
def test_every_page_and_settings_tab_meets_shell_contract(gate_ui, tmp_path, width, height, telegram):
    ui = gate_ui
    page = seed_page(ui, width, height, telegram)
    answer_logs_history(page)
    facts, failures = {}, {}
    try:
        page.goto(ui['url'] + '/')
        page.wait_for_selector('#chat-input', state='attached')
        page.wait_for_selector('#nav-projects-list [data-project-id]', state='attached')
        wanted = 'stack' if width < 720 else 'docked'
        actual = page.locator('html').get_attribute('data-layout')
        if actual != wanted:
            failures['layout'] = {'wanted': wanted, 'actual': actual}
        # The 44px rule keys on the pointer: the touch emulation of a narrow page must report a coarse one, or the
        # rule would silently skip (both engines do under has_touch).
        if width < 720:
            assert page.evaluate("matchMedia('(pointer: coarse)').matches"), 'a touch page reports a coarse pointer'
        if telegram:
            assert page.locator('html').get_attribute('data-ouroboros-host') == 'telegram'
            assert page.evaluate('Telegram.WebApp.platform') == 'ios'
        pages = nav_pages(page)
        assert pages and len(pages) == len(set(pages)), pages
        facts['pages'] = pages
        for name in pages:
            open_nav(page, name)
            root = f'#page-{name}'
            if name == 'settings':
                def measure_settings(view):
                    # A page that moved to Extensions (MCP servers, a skill's form, the skill sources) is walked by its
                    # old address and measured where it is shown, under the same rules.
                    shown_root = '#page-skills' if page.locator('#page-skills').is_visible() else '#page-settings'
                    key = f'settings/{view}'
                    facts[key] = page.evaluate(MEASURE, shown_root)
                    if any(facts[key].values()):
                        failures[key] = facts[key]
                    if view != 'home':
                        label = page.locator(shown_root + ' :is([data-settings-lead-name], [data-extensions-lead-name])').text_content().strip()
                        if label and not page.locator(shown_root + ' > .app-page-header').get_by_role('heading', name=label, exact=True).count():
                            failures[key + '/heading'] = 'the level heading left the accessibility tree'
                    # One leading slot: a deeper level owns Back even when its list still fits beside it.
                    if width < 720:
                        host_back = page.locator('html').get_attribute('data-telegram-back') == 'back'
                        page_back = page.evaluate('() => Boolean(window.__ouroLayers.page()?.back)')
                        control = '[data-shell-back]' if page_back else '[data-mobile-nav-toggle]'
                        if host_back:
                            if page.locator(shown_root + ' .app-page-header [data-shell-back]:visible').count():
                                failures[key + '/navigation'] = 'the page duplicates Telegram Back'
                        elif not page.locator(shown_root + ' .app-page-header ' + control).is_visible():
                            failures[key + '/navigation'] = f'the expected {control} left the header'
                # The home, every page a module registered (the list of skill forms and the fixture skill's form
                # among them), and one editor of a page that lists entries.
                views = walk_settings(page, measure_settings, skill='gate_skill', settle=lambda: rest(page))
                assert {'skill', 'skill/gate_skill', 'skill-sources'} <= set(views), views
                facts['settings-views'] = views
                continue
            if name == 'skills':
                # Extensions is a place with pages, as the Dashboard is: every row of its list opens its page (one
                # column: from the list, which Back returns to), and each is measured.
                door = page.evaluate("async () => (await import('/static/modules/pages.js')).pageById('skills')?.door || ''")
                rows = page.locator(root + ' [data-extensions-open]').all()
                assert [row.get_attribute('data-extensions-open') for row in rows] == ['installed', 'tools', 'browse', 'sources']
                rail = page.locator(root + ' [data-extensions-rail]')
                back = page.locator(root + ' .app-page-header [data-shell-back]')
                for row in rows:
                    row.click()
                    assert row.get_attribute('aria-current') == 'page'
                    if row.get_attribute('data-extensions-open') == 'installed':
                        page.wait_for_selector('.skills-card')
                    # Section levels queue their arrival two frames ahead, before getAnimations() can see it.
                    page.locator(root + ' [data-settings-arrive]:visible').wait_for(state='hidden')
                    rest(page)
                    key = f"{name}/{row.get_attribute('data-extensions-open')}"
                    facts[key] = page.evaluate(MEASURE, root)
                    if any(facts[key].values()):
                        failures[key] = facts[key]
                    # A page alone has Back; beside its list the Places control stays with that list.
                    if not rail.is_visible():
                        if telegram:
                            assert page.evaluate('Telegram.WebApp.BackButton.isVisible'), key
                            assert not back.is_visible(), f'{key} duplicates Telegram Back'
                            page.evaluate('Telegram.WebApp.BackButton.callback()')
                        else:
                            back.click()
                        rail.wait_for(state='visible')
                        rest(page)
                    elif width < 720:
                        # Beside its list one control leads the header: Extensions, reached through Settings' door
                        # (owner 24.11), is a jump and leads with its Back to Settings, as base did for that door;
                        # a place reached by its row leads with the Places control.
                        lead = '[data-shell-back]' if door else '[data-mobile-nav-toggle]'
                        if not page.locator(root + ' .app-page-header ' + lead).is_visible():
                            failures[key + '/navigation'] = f'the leading control {lead} left the header'
                continue
            if name == 'widgets':
                page.wait_for_selector('.widgets-card')
            # Dashboard's vertical rail replaced its strip; every registered view still gets measured.
            tab_selector = ' [data-dashboard-tab]' if name == 'dashboard' else ' .app-tab-strip [role="tab"]'
            tabs = page.locator(root + tab_selector).all()
            if name == 'dashboard':
                registered = ['activity', 'logs', 'consciousness', 'costs', 'updates', 'storage', 'evolution']
                assert [tab.get_attribute('data-dashboard-tab') for tab in tabs] == registered
            for index in range(max(1, len(tabs))):
                tab_name = 'page'
                if tabs:
                    if name == 'dashboard' and not tabs[index].is_visible():
                        page.evaluate("() => window.__ouroLayers.back('control')")
                        rest(page)
                    tabs[index].click()
                    tab_name = tabs[index].get_attribute('data-dashboard-tab') if name == 'dashboard' else tabs[index].inner_text().strip()
                if name == 'dashboard' and tab_name == 'logs':
                    # Logs as it reads once its history answered (LOGS_HISTORY), every filter counting; its chips before
                    # that read are test_logs_first_filters_are_in_reach_before_and_after_the_first_history_read's.
                    page.wait_for_function(LOGS_READ)
                rest(page)
                key = f'{name}/{tab_name}'
                facts[key] = page.evaluate(MEASURE, root)
                if any(facts[key].values()):
                    failures[key] = facts[key]
                if name == 'dashboard':
                    label = page.locator(root + ' [data-dashboard-lead-name]').text_content().strip()
                    if label and not page.locator(root + ' > .app-page-header').get_by_role('heading', name=label, exact=True).count():
                        failures[key + '/heading'] = 'the page heading left the accessibility tree'
        facts['sidebar'] = sidebar_metrics(page)
        if len(facts['sidebar']) != 1:
            failures['sidebar'] = facts['sidebar']
        # Also audit the open drawer, including its controls and overflow.
        facts['sidebar-controls'] = page.evaluate(MEASURE, '#primary-sidebar')
        if any(facts['sidebar-controls'].values()):
            failures['sidebar-controls'] = facts['sidebar-controls']
    finally:
        path = save_evidence(tmp_path, f'gate-{ui["engine"]}-{width}x{height}-{telegram}', facts)
        page.close()
    summary = {key: {kind: len(rows) for kind, rows in value.items()}
               if isinstance(value, dict) and 'small' in value else value for key,value in failures.items()}
    assert not failures, f'{ui["engine"]} {width}x{height}, evidence {path}:\n{json.dumps(summary, indent=2)}'


# Logs' first filters as a finger meets them where they stand (no scrolling): each chip's box, padding and count, and
# for each of the gate's four reach points (centre ±21 px) whether it lands on the chip or,
# if not, what it lands on; the strip's own box and gap beside them.
LOGS_REACH = """(keys) => {
    const strip = document.getElementById('log-filters'), sb = strip.getBoundingClientRect(), ss = getComputedStyle(strip);
    const name = e => e && (e.tagName.toLowerCase() + (e.dataset.logKind === undefined ? '' : `[${e.dataset.logKind || 'all'}]`) +
        [...e.classList].slice(0, 2).map(c => '.' + c).join(''));
    const round = n => Math.round(n * 10) / 10;
    return {strip: {left: round(sb.left), right: round(sb.right), gap: ss.columnGap, padding: [ss.paddingLeft, ss.paddingRight]},
        chips: keys.map(key => {
            const chip = strip.querySelector(`[data-log-kind="${key}"]`), r = chip.getBoundingClientRect();
            const s = getComputedStyle(chip), cx = r.left + r.width / 2, cy = r.top + r.height / 2;
            return {label: chip.querySelector('.filter-chip-label').textContent, count: chip.querySelector('.filter-count').textContent,
                shown: !chip.hidden, box: [round(r.left), round(r.right), round(r.width), round(r.height)],
                padding: [s.paddingLeft, s.paddingRight],
                misses: [[cx - 21, cy], [cx + 21, cy], [cx, cy - 21], [cx, cy + 21]].map(([x, y]) => {
                    const t = document.elementFromPoint(x, y);
                    return t && (t === chip || chip.contains(t)) ? null : {at: [round(x), round(y)], on: name(t)};
                }).filter(Boolean)};
        })};
}"""
LOGS_REACH_VIEWPORTS = [(320, 640, False), (360, 844, False), (390, 780, True)]
# A synthetic one-glyph label for All through the app's translation overlay.
SHORT_ALL = 'I'


@pytest.mark.parametrize('width,height,telegram', LOGS_REACH_VIEWPORTS,
    ids=[f'{w}x{h}' + ('-telegram' if tg else '') for w, h, tg in LOGS_REACH_VIEWPORTS])
def test_logs_first_filters_are_in_reach_before_and_after_the_first_history_read(gate_ui, tmp_path, width, height,
                                                                                    telegram):
    """#4599: a narrow filter's reach overhangs or is clipped before a count gives it width. Check both All and Tools
    with a held read and again with real counts, in English and with a synthetic narrow translation of All."""
    # Keep one browser per engine/viewport; give each language its own page and boot reads.
    failures = dict(_measure_logs_reach(gate_ui, tmp_path, width, height, telegram, label)
                    for label in ('All', SHORT_ALL))
    assert not any(detail for detail in failures.values()), json.dumps({str(path): detail for path, detail in failures.items()})


def _measure_logs_reach(gate_ui, tmp_path, width, height, telegram, label):
    from playwright.sync_api import expect

    page = seed_page(gate_ui, width, height, telegram)
    answer_logs_history(page)
    held, facts = [], {}
    language = 'english' if label == 'All' else 'short-all'
    name = f'logs-reach-{gate_ui["engine"]}-{width}x{height}-{telegram}-{language}'
    if label == SHORT_ALL:
        # Boot and each socket refresh must read the same memory. An English refresh must not race the overlay.
        payload = {'language': 'x-short', 'chosen': True, 'english': False, 'revision': 1,
                   'entries': {'All\x1f#log-filters': {'text': label}}}
        page.route(lambda url: urlparse(url).path == '/api/ui/i18n',
                   lambda route: route.fulfill(json=payload) if route.request.method == 'GET' else route.fallback())
    page.route('**/api/logs/events*', lambda route: held.append(route))  # the first of Logs' four reads, held

    def measure(state, all_count, tools_count):
        # For the mounted (or repainted) row this is the overlay's output, not a fetch or a socket-open signal.
        expect(page.locator('#log-filters [data-log-kind=""] .filter-chip-label')).to_have_text(label)
        rest(page)
        facts[state] = page.evaluate(LOGS_REACH, ['', 'tools'])
        setup_browser.capture(page, f'{name}-{state}')
        assert [(chip['label'], chip['count'], chip['shown']) for chip in facts[state]['chips']] == [
            (label, all_count, True), ('Tools', tools_count, True)], facts[state]

    try:
        page.goto(gate_ui['url'] + '/')
        page.wait_for_selector('#chat-input', state='attached')
        assert page.evaluate("matchMedia('(pointer: coarse)').matches"), 'a touch page reports a coarse pointer'
        if telegram:
            assert page.locator('html').get_attribute('data-ouroboros-host') == 'telegram', 'the true Telegram host'
            assert page.evaluate('innerWidth') == width, 'measured at the host width'
        open_nav(page, 'dashboard')
        tab = page.locator('#page-dashboard [data-dashboard-tab="logs"]')
        if not tab.is_visible():  # a phone's Dashboard may open on its last page: its list first, as the gate does
            page.evaluate("() => window.__ouroLayers.back('control')")
            rest(page)
        # A socket opening after Logs is shown would start the read again and drop the held one (logs.js ws 'open').
        page.wait_for_function('() => window.__ouroWs.isConnected()')
        with page.expect_request('**/api/logs/events*') as asked:
            tab.click()
        # The route handler runs inside a later call to the page (#4595): the shared bounded wait for that route.
        history = setup_browser.held_route(page, lambda: held, asked.value, 'GET')
        page.wait_for_function("() => document.querySelector('.logs-history-status')?.textContent.includes('Loading')")
        measure('held', '', '')
        assert held == [history], 'the first history read is out and held'
        history.fulfill(json={'entries': LOGS_HISTORY['events']})
        page.wait_for_function(LOGS_READ)
        assert page.locator('.logs-history-status').text_content() == '', 'every history read answered whole'
        measure('read', '2', '1')
        assert held == [history], 'the same history read produced the counts'
    finally:
        path = save_evidence(tmp_path, name, facts)
        page.close()
    failures = {state: failed for state, fact in facts.items()
                if (failed := [chip for chip in fact['chips'] if min(chip['box'][2:]) < 44 or chip['misses']])}
    return path, failures


def test_main_header_keeps_one_row_whatever_width_its_words_set(gate_ui, tmp_path):
    """DESIGN "Page header": one row that never wraps. At the first docked width Main's bar is narrow (Restart and
    the budget wait in the status Shade since More ended, #2324) and this Mac's face left its commands about ten
    pixels; a wider face (Linux WebKit set them two rows high) moves nothing onto a second row and nothing out of the
    bar: the commands keep their place and the status yields, its word dropping whole while its mark stays. A word
    too wide for its place drops."""
    page = seed_page(gate_ui, 720, 844)
    facts = {}
    try:
        page.goto(gate_ui['url'] + '/')
        page.wait_for_selector('#chat-input', state='attached')
        page.wait_for_selector('#nav-projects-list [data-project-id]', state='attached')
        # Every word in the bar set wider than any face the shell ships with would set it (a control does not
        # inherit letter-spacing, so each element takes it); then the status word alone, wider than any bar.
        for step, rule in (('wide-face', '#page-chat .chat-page-header, #page-chat .chat-page-header *'),
                           ('wide-word', '#page-chat .chat-page-header .rw-trigger .status-badge')):
            page.add_style_tag(content=rule + (' { letter-spacing: 0.3em; }' if step == 'wide-face'
                                               else ' { letter-spacing: 6em; }'))
            # The word is fitted when its text or the bar's width changes (room_work.js fitWord); a real face is
            # there at first paint, so the bar is made to fit it again: one pixel wider and back.
            for width in (721, 720):
                page.set_viewport_size({'width': width, 'height': 844})
                settle(page)
            facts[step] = page.locator('#page-chat .chat-page-header').evaluate("""bar => {
                const shown = """ + SHOWN + """;
                const box = bar.getBoundingClientRect();
                const within = (e) => { const r = e.getBoundingClientRect();
                    return r.left >= box.left - 1 && r.right <= box.right + 1 && r.top >= box.top - 1
                        && r.bottom <= box.bottom + 1; };
                const commands = [...bar.querySelectorAll('.app-page-actions :is(button, summary)')].filter(shown);
                const status = bar.querySelector('.rw-trigger'), word = status?.querySelector('.status-badge');
                return {height: box.height, commands: commands.map((node) => node.textContent.trim()),
                    outside: commands.filter((node) => !within(node)).map((node) => node.textContent.trim()),
                    mark: Boolean(status && shown(status) && within(status)), dropped: status?.dataset.word === 'off',
                    wordShown: Boolean(word && shown(word)),
                    wordClipped: Boolean(word && word.scrollWidth > word.clientWidth + 1)};
            }""")
        save_evidence(tmp_path, f'gate-{gate_ui["engine"]}-main-header-wide-words', facts)
    finally:
        page.close()
    for step, fact in facts.items():
        assert fact['height'] <= 56.1, (step, fact)
        assert fact['commands'] == ['Panic'] and not fact['outside'], (step, fact)
        # The word shows whole or not at all, and its mark stays in the bar either way.
        assert fact['mark'] and (fact['dropped'] != fact['wordShown']) and not fact['wordClipped'], (step, fact)
    assert facts['wide-word']['dropped'], facts


@pytest.mark.parametrize('width,height', [(390, 844), (844, 320)])
def test_projects_scroll_by_touch_without_a_second_sidebar_scroller(subscription_ui, tmp_path, width, height):
    # CDP is Chromium-specific. The geometry matrix above covers both engines.
    if os.environ.get('OUROBOROS_UI_BROWSER_ENGINE', 'chromium') != 'chromium':
        pytest.skip('CDP Input.dispatchTouchEvent requires Chromium')
    page = seed_page(subscription_ui, width, height, touch=True)
    try:
        page.goto(subscription_ui['url'] + '/')
        page.wait_for_selector('#nav-projects-list [data-project-id]', state='attached')
        scrollers = sidebar_metrics(page)
        page.locator('#nav-projects-list [data-project-id]').first.scroll_into_view_if_needed()
        settle(page)
        position = page.locator('#nav-projects-list').evaluate("""list => {
            let e = list;
            while (e && !(e.scrollHeight > e.clientHeight+1 &&
                ['auto','scroll'].includes(getComputedStyle(e).overflowY))) e=e.parentElement;
            if (!e) throw Error('Projects has no scrolling pane');
            window.gateScroller=e;
            const r=e.getBoundingClientRect();
            return {x:r.left+r.width/2,y:Math.min(r.bottom,innerHeight)-24,travel:Math.min(140,r.height-48),before:e.scrollTop};
        }""")
        assert position['travel'] >= 24, position
        cdp = page.context.new_cdp_session(page)
        try:
            for i in range(9):
                cdp.send('Input.dispatchTouchEvent', {'type':'touchStart' if i == 0 else 'touchMove',
                    'touchPoints':[{'x':position['x'], 'y':position['y'] - position['travel']*i/8, 'id':1}]})
                page.wait_for_timeout(24)
            cdp.send('Input.dispatchTouchEvent', {'type':'touchEnd', 'touchPoints':[]})
            page.wait_for_timeout(200)
        finally:
            cdp.detach()
        after = page.evaluate('gateScroller.scrollTop')
        facts = {'scrollers':scrollers, 'gesture':position, 'after':after}
        save_evidence(tmp_path, f'gate-touch-{width}x{height}', facts)
        assert after > position['before'] + 8, facts
        assert len(scrollers) == 1, facts
    finally:
        page.close()


def test_content_regions_fit_with_touch_controls_and_local_table_scroll(gate_ui):
    """Independent green proof for L3's bodies while L1's shell is integrating."""
    page = seed_page(gate_ui, 360, 844)
    results = {}
    # Settings' walk reaches the pages that moved to Extensions by their old addresses: the shown place's shell.
    scopes = {'files': '.files-layout', 'skills': '.skills-scroll',
              'widgets': '.widgets-scroll', 'dashboard': '.dashboard-shell', 'settings': '.page.active .settings-shell'}
    try:
        page.goto(gate_ui['url'] + '/')
        page.wait_for_selector('#chat-input', state='attached')
        for name, scope in scopes.items():
            open_nav(page, name)
            if name == 'skills':
                # A phone opens Extensions as its list; its Skills row opens the installed skills.
                page.locator('#page-skills [data-extensions-open="installed"]').click()
                page.wait_for_selector('.skills-card')
            if name == 'widgets':
                page.wait_for_selector('.widgets-card')
            if name == 'dashboard':
                page.locator('[data-dashboard-tab="costs"]').click()
                page.wait_for_function("document.querySelector('#cost-by-model .cost-cell-name')?.textContent.length > 200")
                cell = page.locator('#cost-by-model .cost-cell-name').first
                # The cell is the amount's neighbour: a name longer than its column ends in an ellipsis in place.
                assert cell.evaluate('e => e.scrollWidth > e.clientWidth'), 'the fixture name is longer than its cell'
                assert cell.evaluate('e => getComputedStyle(e).textOverflow') == 'ellipsis'
            if name == 'settings':
                walk_settings(page, lambda view: results.__setitem__('settings/' + view, page.evaluate(MEASURE, scope)),
                              skill='gate_skill', settle=lambda: rest(page))
                # The overview's rail row exists only in two panes; hidden rows have no touch target.
                for row in page.locator(f'{HOME} [data-settings-open]:visible').all():
                    assert row.bounding_box()['height'] >= 44, row.get_attribute('data-settings-open')
            else:
                settle(page)
                results[name] = page.evaluate(MEASURE, scope)
        assert not {k:v for k,v in results.items() if any(v.values())}, json.dumps(results, indent=2)

        # Regression sensitivity: a name cell allowed to grow (the old recipe) must make the same probe fail: the long
        # name would widen its table past its card and the tab body would scroll sideways.
        open_nav(page, 'dashboard')
        page.locator('[data-dashboard-tab="costs"]').click()
        page.add_style_tag(content='.cost-cell-name { max-width: none; overflow: visible; }')
        settle(page)
        broken = page.evaluate(MEASURE, '.dashboard-shell')
        assert any(row['node'].startswith('div#page-costs') for row in broken['overflow']), broken

        # The same sensitivity for Settings: a home row wider than its card must make the home's own probe fail.
        open_nav(page, 'settings')
        page.add_style_tag(content='#page-settings .settings-door { min-width: 140%; }')
        settle(page)
        broken = page.evaluate(MEASURE, '.settings-shell')
        assert any('settings-home' in row['node'] for row in broken['overflow']), broken
    finally:
        page.close()
