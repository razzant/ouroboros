"""Temporary keyless Linux observations. Keep geometry, timing and identifiers only; no payloads or logs."""
from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
import json
import re
import sys

import pytest

from tests import test_account_resources_browser as accounts
from tests import test_widgets_ui_browser_heights as widgets
from tests._shared import producer_evidence_dir
from tests.settings_browser_helpers import SETTLED
from tests.test_composer_first_frame_browser import LANE, LANE_WRITTEN, PROBE, _frames, _phase
from tests.test_effort_range_browser import _launch, _open_chat
from tests.test_ui_smoke_playwright import direct_server_with_data  # noqa: F401

pytestmark = pytest.mark.ui_browser
subscription_ui, resources_ui, more_ui = accounts.subscription_ui, accounts.resources_ui, accounts.more_ui
QUOTA = '**/api/claudexor/status?view=quota'

# Name one actual fetch without replacing the store. Forward its normal response and hold delivery at the page boundary.
ACCOUNT_GATE = r"""() => {
    const q = window.__d21Account = {writes: [], otherReplies: [], wheels: [], samples: [], scrolls: []};
    const native = window.fetch.bind(window);
    const scroll = Object.getOwnPropertyDescriptor(Element.prototype, 'scrollTop');
    Object.defineProperty(Element.prototype, 'scrollTop', {...scroll, set(value) {
        if (this !== q.box) return scroll.set.call(this, value);
        const at = performance.now(), before = scroll.get.call(this);
        const writer = ['preservePage', 'preserve', 'restore', 'place', 'page_places.js', 'account_resources.js']
            .filter(name => (new Error().stack || '').includes(name));
        scroll.set.call(this, value);
        q.writes.push({at, before, after: scroll.get.call(this), value: Number(value), writer});
    }});
    window.fetch = async (input, init) => {
        const url = new URL(input?.url || input, location.href);
        const view = url.searchParams.get('view');
        if (url.origin !== location.origin || url.pathname !== '/api/claudexor/status' || (view && view !== 'quota'))
            return native(input, init);
        const controlled = q.arm && view === 'quota';
        const a = {kind: view || 'full', asked: performance.now()};
        if (controlled) {
            q.arm = false;
            a.id = q.id;
            q.answer = a;
            const headers = new Headers(init?.headers);
            headers.set('X-D21-Answer', a.id);
            init = {...init, headers};
        } else {
            q.otherReplies.push(a);
        }
        let response;
        try { response = await native(input, init); }
        catch (error) { a.failedAt = performance.now(); throw error; }
        a.arrived = performance.now(); a.status = response.status; a.echo = response.headers.get('X-D21-Answer');
        const json = response.json.bind(response);
        response.json = async () => {
            try {
                const data = await json();
                a.parsed = {at: performance.now(), stamp: q.stamp?.(data)};
                return data;
            } catch (error) { a.failedAt = performance.now(); throw error; }
        };
        if (!controlled) return response;
        return new Promise(resolve => {
            q.release = () => {
                q.release = null;
                a.releasedAt = performance.now();
                resolve(response);
            };
        });
    };
}"""

ARM_QUOTA = r"""async ([id, row, expected]) => {
    const {claudexorStatus: store} = await import('/static/modules/claudexor_status_store.js');
    const q = window.__d21Account;
    q.id = id;
    q.stamp = payload => {
        const snap = payload?.quota?.find(item => item.subject?.subject_id === 'account-19' && item.subject.harness === 'claude');
        return snap ? [snap.observed_at, snap.constraints.find(w => w.id === 'session')?.used_ratio] : null;
    };
    q.row = () => document.querySelector(row);
    q.percent = () => {
        const meta = q.row()?.querySelectorAll('.harness-account-meta .meta-fact, .resource-window dd') || [];
        return [...meta].map(node => node.textContent.trim().match(/(?:^|\s)(\d+)% used\b/)?.[1])
            .find(value => value !== undefined) ?? null;
    };
    const before = store.snapshot;
    q.baseline = {at: performance.now(), stamp: q.stamp(before), percent: q.percent()};
    const same = stamp => stamp?.[0] === expected[0] && stamp[1] === expected[1];
    q.stopStore = store.subscribe(({snapshot}) => {
        const parsed = q.answer?.parsed, stamp = q.stamp(snapshot);
        if (!q.applied && q.capture && parsed && snapshot !== before && same(parsed.stamp)
                && same(stamp) && snapshot.reads?.quota === 'ok')
            q.applied = {...q.capture(), stamp};
    });
    q.arm = true;
    void store.observe({afterCurrent: true}).then(snapshot => {
        q.observationFinished = {at: performance.now(), stamp: q.stamp(snapshot)};
    });
    return q.baseline;
}"""

WHEEL = """(box, [selector, delta, aimY, arm, percent]) => {
    const q = window.__d21Account, listen = new AbortController();
    q.box = box;
    const sample = q.capture = () => {
        const range = box.getBoundingClientRect(), rect = box.querySelector(selector)?.getBoundingClientRect();
        const top = box.scrollTop, max = Math.max(0, box.scrollHeight - box.clientHeight);
        const anchorY = rect ? (rect.top + rect.bottom) / 2 : null;
        const target = anchorY === null ? null : Math.max(0, Math.min(max, top + anchorY - aimY));
        return {at: performance.now(), top, max, anchorY, anchorVisible: Boolean(rect && rect.bottom > range.top && rect.top < range.bottom),
            target, remaining: target === null ? null : target - top, percent: q.percent(), writes: q.writes.length};
    };
    const start = q.start = sample(), direction = Math.sign(delta);
    q.target = {requestedDelta: delta, requestedTop: start.top + delta,
        nominalTop: Math.max(0, Math.min(start.max, start.top + delta)), aimY, anchor: selector};
    box.addEventListener('scroll', () => q.scrolls.push({at: performance.now(), top: box.scrollTop}),
        {passive: true, signal: listen.signal});
    addEventListener('wheel', event => q.wheels.push({at: performance.now(), trusted: event.isTrusted,
        deltaY: event.deltaY, deltaMode: event.deltaMode, inBox: box.contains(event.target)}),
        {capture: true, passive: true, signal: listen.signal});
    const originalRow = q.row();
    const valueObserved = s => {
        if (!q.answer?.releasedAt || s.percent === q.baseline.percent) return;
        q.percentDeparture ??= s;
        if (s.percent === percent) q.valueChange ??= s;
    };
    const rowPaint = new MutationObserver(changes => {
        if (!q.answer?.releasedAt) return;
        const current = q.row();
        const touches = node => node === originalRow || node === current ||
            (current && node.contains(current)) || (originalRow && node.contains(originalRow));
        const updated = !q.rowUpdate && changes.some(change => current?.contains(change.target)
            || originalRow?.contains(change.target) || [...change.addedNodes, ...change.removedNodes].some(touches));
        if (updated || (!q.valueChange && q.percent() !== q.baseline.percent)) {
            const s = sample();
            if (updated) q.rowUpdate = s;
            valueObserved(s);
        }
    });
    rowPaint.observe(box, {characterData: true, childList: true, subtree: true});
    q.stop = () => { listen.abort(); rowPaint.disconnect(); q.stopStore(); q.box = null; };
    let last = start, quiet = 0, quietAt = start.at, travel = 0, sawIntermediate = false, sawWheel = false;
    const rest = (s, frames, since) => frames >= 12 && s.at - since >= 180;
    const frame = () => {
        if (listen.signal.aborted) return;
        const s = sample(), same = ['top', 'max', 'anchorY', 'writes'].every(name => s[name] === last[name]);
        valueObserved(s);
        quiet = same ? quiet + 1 : 0;
        if (!same) quietAt = s.at;
        const wheel = q.wheels[0];
        // WebKit at device scale 2 need not expose the automation delta in CSS pixels. Record, don't normalize it.
        const ownWheel = wheel?.trusted && wheel.inBox && Math.sign(wheel.deltaY) === direction;
        if (ownWheel && !sawWheel) {
            sawWheel = true;
            quiet = 0; quietAt = s.at; // pre-gesture quiet is not rest after this wheel
        }
        const advance = ownWheel && (s.top - last.top) * direction > 0 && s.writes === last.writes;
        if (advance) travel++;
        const interior = advance && (q.target.nominalTop - s.top) * direction > 1;
        sawIntermediate ||= interior;
        q.samples.push({...s, advance: Boolean(advance)});
        const quietNow = rest(s, quiet, quietAt);
        if (q.release && ownWheel && s.anchorY !== null && ((arm === 'moving' && interior) || quietNow)) {
            q.answer.release = {...s, quietAt, atRest: !interior, advanceFrames: travel,
                singleFrame: !interior && travel === 1, sawIntermediate};
            q.release();
        }
        if (q.observationFinished && q.applied && s.percent === percent && quietNow && s.at - q.applied.at >= 180) {
            q.end = {...s, quietAt, advanceFrames: travel, achievedShift: s.top - start.top};
            q.stop(); return;
        }
        if (s.at - start.at > 6500) {
            q.timeoutSample = s;
            q.release?.(); // Don't strand the measured request even when there was no usable gesture.
            q.stop(); return;
        }
        last = s;
        requestAnimationFrame(frame);
    };
    requestAnimationFrame(frame);
}"""

ACCOUNT_FACTS = """() => {
    const q = window.__d21Account;
    if (!q) return null;
    q.release?.(); q.stop?.(); q.stopStore?.();
    const {answer, baseline, start, target, wheels, samples, scrolls, applied, rowUpdate, valueChange, percentDeparture,
        observationFinished, writes, otherReplies, end, timeoutSample} = q;
    return {answer, baseline, start, target, wheels, samples, scrolls, applied, rowUpdate, valueChange, percentDeparture,
        observationFinished, writes, otherReplies, end, timeoutSample};
}"""


def motion_at(trace, milestone):
    """Directional observations on both sides of this point, within one scrollTop-write epoch."""
    if not milestone:
        return {'state': 'absent'}
    delta = trace['target']['requestedDelta']
    direction = 1 if delta > 0 else -1
    at, top, writes = (milestone[key] for key in ('at', 'top', 'writes'))
    wheel_at = trace['wheels'][0]['at']
    before = next((s for s in reversed(trace['samples']) if wheel_at <= s['at'] < at and s['advance']
                   and s['writes'] == writes and (top - s['top']) * direction >= 0), None)
    # A later frame's `advance` may refer entirely to movement *before* `at`.
    after = next((s for s in trace['samples'] if at < s['at'] and s['writes'] == writes
                  and (s['top'] - top) * direction > 0), None)
    return {'state': 'continued' if before and after else 'unproven', 'point': milestone,
            'before': before, 'after': after}


def account_window(trace):
    """Keep independent observations even if the answer/gesture later fails its checks."""
    start = (trace.get('baseline') or {}).get('at')
    stop = (trace.get('end') or trace.get('timeoutSample') or {}).get('at')
    release_at = (trace.get('answer') or {}).get('releasedAt')
    if start is None or stop is None:
        return {}
    competing = [read for read in trace['otherReplies'] if read['asked'] <= stop and
                 (read.get('failedAt') or (read.get('parsed') or {}).get('at') or stop) >= start]
    writes = ([write for write in trace['writes'] if release_at <= write['at'] <= stop]
              if release_at is not None else None)
    return {'competingReads': competing, 'replyWindowWrites': writes}


def account_coverage(trace, release, variant, *, competing):
    reply, end = trace['answer'], trace['end']
    sent = reply['release']
    motion = {key: motion_at(trace, trace.get(key)) for key in ('applied', 'rowUpdate', 'valueChange')}
    required = ['applied'] + (['rowUpdate'] if trace.get('rowUpdate') else [])
    if variant == 'changed':
        required.append('valueChange')
    gaps = []
    if competing:
        gaps.append('competing status read in the measurement window')
    if not sent['advanceFrames']:
        gaps.append('no observed travel before the reply')
    if release == 'moving':
        if sent['atRest']:
            gaps.append('released at rest; no interior frame for release')
        gaps.extend(f'{step}: continuation unproven' for step in required if motion[step]['state'] != 'continued')
    elif not sent['atRest']:
        gaps.append('rest before release unproven')
    subject = 'changed value' if variant == 'changed' else 'unchanged control'
    return {'measurement': 'gap' if gaps else 'observed', 'subject': subject, 'gaps': gaps,
            'motion': motion,
            'originalTargetGap': trace['target']['nominalTop'] - end['top']}


@pytest.mark.parametrize('variant', ['unchanged', 'changed'])
@pytest.mark.parametrize('site', ['first-down-19', 'shrink-minus32', 'shrink-up-09'])
@pytest.mark.parametrize('release', ['moving', 'rest'])
@pytest.mark.parametrize('more_ui', ['webkit'], indirect=True)
def test_d21_accounts_single_quota_reply(more_ui, release, site, variant, tmp_path):
    from playwright.sync_api import Error as PlaywrightError, expect

    page, ui = more_ui
    assert sys.platform == 'linux' and page.context.browser.browser_type.name == 'webkit'
    id_ = f'{site}-{release}-{variant}'
    dest = producer_evidence_dir(tmp_path / 'evidence', 'd21-qualification') / f'accounts-{id_}.json'
    facts = {'site': site, 'arm': release, 'variant': variant, 'measurement': 'check_failed',
             'phase': 'preparing', 'matchedRequests': 0}
    trace = None
    try:
        if site.startswith('shrink'):
            page.set_viewport_size({'width': 1100, 'height': 1080})
            ui['fixture']['status']['resources'][19]['resets']['value'] = []
        accounts.budgets(ui, 18, number=19)
        page.add_init_script(f'({ACCOUNT_GATE})()')
        level = accounts.show_more_page(page, ui)
        anchor = '[data-profile="account-19"] [data-resources]'
        target = f'{accounts.PROVIDER} {anchor}'
        aim = None
        if site.startswith('shrink'):
            page.mouse.click(*accounts.wheel_to(page, target))
            expect(page.locator(target)).to_have_attribute('aria-expanded', 'true')
            x, y = accounts.wheel_to(page, target, inset=160)
            accounts.budgets(ui, 0, number=19)
            accounts.observe(page, ui, 61, number=19)
            expect(page.locator(accounts.row(19))).not_to_contain_text('Workspace budget')
            accounts.assert_at(page.locator(target), (x, y))
            aim = y + 32
            if site == 'shrink-up-09':
                page.mouse.wheel(0, -32)  # the preceding gesture in the original shrink case, not a repeat of the measured one
                accounts.wait_at_y(page, target, aim)
                anchor, aim = '[data-profile="account-09"] [data-resources]', None
        else:
            expect(page.locator(accounts.row(19) + ' .harness-account-meta')).to_contain_text(re.compile(r'\b\d+% used\b'))

        status = copy.deepcopy(ui['fixture']['status'])
        quota = status['quota'][19]
        session = next(window for window in quota['constraints'] if window['id'] == 'session')
        baseline = [quota['observed_at'], session['used_ratio']]
        if variant == 'changed':
            quota['observed_at'] = (max(datetime.now(timezone.utc), datetime.fromisoformat(baseline[0].replace('Z', '+00:00')))
                                    + timedelta(milliseconds=1)).isoformat()
            session['used_ratio'] = 0.73
        expected = [quota['observed_at'], session['used_ratio']]
        facts.update(phase='arming', expectedStamp=expected, inputStamp=baseline)

        def answer(route):
            if route.request.headers.get('x-d21-answer') != id_:
                route.fallback()
                return
            facts['matchedRequests'] += 1
            # All subsequent ordinary reads serve the same new fact; don't roll the controlled row back.
            ui['fixture']['status']['quota'][19] = quota
            route.fulfill(json=accounts.setup_browser.passive_status(status), headers={'X-D21-Answer': id_})

        page.route(QUOTA, answer)
        displayed = page.evaluate(ARM_QUOTA, [id_, accounts.row(19), expected])['percent']
        assert displayed is not None and displayed != '73', f'{id_}: no distinct baseline display'
        # The closed row can show the worst of its windows rather than this particular session's percentage.
        percent = '73' if variant == 'changed' else displayed
        page.wait_for_function('() => typeof window.__d21Account.release === "function"', timeout=12_000)
        page.evaluate(SETTLED)
        geometry = level.evaluate("""(box, [anchor, aim]) => {
            const b = box.getBoundingClientRect(), a = box.querySelector(anchor).getBoundingClientRect();
            const x = (b.left + b.right) / 2, y = (b.top + b.bottom) / 2;
            return {x, y, aim: aim ?? y, delta: aim === null ? Math.round((a.top + a.bottom) / 2 - y) : -32};
        }""", [anchor, aim])
        assert (geometry['delta'] > 0 if site == 'first-down-19' else geometry['delta'] < 0), geometry
        page.mouse.move(geometry['x'], geometry['y'])
        level.evaluate(WHEEL, [anchor, geometry['delta'], geometry['aim'], release, percent])
        facts['phase'] = 'sampling'
        page.mouse.wheel(0, geometry['delta'])  # one trusted input, no retries or substitutions
        page.wait_for_function('() => window.__d21Account.end || window.__d21Account.timeoutSample', timeout=10_000)
        trace = page.evaluate(ACCOUNT_FACTS)
        facts.update(trace)
        window = account_window(trace)
        facts.update(window)
        reply, applied, end = trace.get('answer'), trace.get('applied'), trace.get('end')
        sent, parsed = (reply.get('release'), reply.get('parsed')) if reply else (None, None)
        wheels = trace['wheels']
        row_changed, finished = trace.get('valueChange'), trace.get('observationFinished')
        facts['phase'] = 'validating answer and gesture'
        assert (facts['matchedRequests'] == 1 and reply and reply['id'] == reply['echo'] == id_ and reply['status'] == 200
                and trace['baseline']['stamp'] == baseline and trace['baseline']['percent'] == displayed
                and len(wheels) == 1 and wheels[0]['trusted'] and wheels[0]['inBox']
                and wheels[0]['deltaY'] * geometry['delta'] > 0
                and sent and parsed and applied and finished and end
                and parsed['stamp'] == applied['stamp'] == finished['stamp'] == expected
                and reply['asked'] <= reply['arrived'] <= wheels[0]['at'] <= sent['at'] <= reply['releasedAt']
                <= parsed['at'] <= applied['at'] <= finished['at'] <= end['at']
                and (site != 'first-down-19' or trace['start']['top'] == 0)), f'{id_}: incomplete answer/gesture trace'
        assert end['percent'] == percent and end['anchorY'] is not None, id_
        if variant == 'changed':
            assert (row_changed and row_changed['percent'] == percent
                    and parsed['at'] <= row_changed['at'] <= end['at']), f'{id_}: no observed change to 73%'
        else:
            assert not trace.get('percentDeparture') or window['competingReads'], f'{id_}: the value did not stay unchanged'
        row_update = trace.get('rowUpdate')
        assert not row_update or reply['releasedAt'] <= row_update['at'] <= end['at'], id_
        facts.update(phase='measured', **account_coverage(trace, release, variant, competing=window['competingReads']))
    finally:
        if trace is None:
            try:
                facts['partial'] = page.evaluate(ACCOUNT_FACTS)
            except PlaywrightError:
                facts['partial'] = 'page unavailable'
        dest.write_text(json.dumps(facts, indent=2), encoding='utf-8')


OPEN_CAPSULE = """node => {
    const area = node.closest('.chat-input-area'), panel = area.closest('.project-panel');
    const row = area.querySelector('.chat-toolbar-row'), field = area.querySelector('.chat-field');
    const head = node.querySelector('.chat-capsule-head'), strip = node.querySelector('.chat-context-strip, [data-effort-strip]');
    const options = [...node.querySelectorAll('[role="radio"], [role="slider"]')];
    const box = n => n.getBoundingClientRect(), r = box(row), c = box(node), s = box(strip);
    const focus = document.activeElement;
    return {panel: box(panel).width, row: r.width, rowHeight: r.height, fieldHeight: box(field).height,
        compose: area.offsetHeight, reserve: parseFloat(getComputedStyle(area).getPropertyValue('--chat-composer-height')),
        lane: getComputedStyle(row).getPropertyValue('--chat-feed-lane').trim(),
        expanded: head.getAttribute('aria-expanded'), fit: node.dataset.fit || '', solo: row.dataset.ownerSolo || '',
        capsuleInside: c.left >= r.left - 1 && c.right <= r.right + 1,
        stripInside: s.width > 0 && s.left >= c.left - 1 && s.right <= c.right + 1,
        stripViewport: strip.clientWidth, stripContent: strip.scrollWidth, scroll: strip.scrollLeft,
        options: options.length, tabbable: options.filter(el => el.tabIndex >= 0).length,
        focusOnHead: focus === head, focusOnOption: options.includes(focus),
        optionNamePresent: focus?.hasAttribute('aria-label') || Boolean(focus?.textContent.trim())};
}"""


@pytest.mark.parametrize('kind', ['effort', 'context'])
def test_d21_open_capsule_through_project_lane(direct_server_with_data, kind, tmp_path):  # noqa: F811
    from playwright.sync_api import Error as PlaywrightError, sync_playwright
    from ouroboros.projects_registry import create_project

    url, room = direct_server_with_data['url'], 'panel-pchat-lane-probe'
    create_project(direct_server_with_data['data_dir'], 'lane-probe', name='Lane probe')
    dest = producer_evidence_dir(tmp_path / 'evidence', 'd21-qualification') / f'open-capsule-{kind}-webkit.json'
    facts = {'kind': kind, 'phase': 'preparing', 'measurement': 'check_failed'}
    with sync_playwright() as pw:
        browser, page = _launch(pw, 'webkit', viewport={'width': 1440, 'height': 900}, reduced_motion='no-preference')
        selector = f'#{room} .chat-' + ('effort-range' if kind == 'effort' else 'context-mode')
        cap = page.locator(selector)
        head = cap.locator('.chat-capsule-head')

        def settle(open_):
            page.wait_for_function("""([selector, open]) => { const node = document.querySelector(selector);
                return node?.dataset.open === open && !node.getAnimations({subtree: true})
                    .some(a => a.pending || a.playState === 'running'); }""", arg=[selector, str(open_).lower()])
            _frames(page)

        def open_frames():
            return page.evaluate("room => (__composerPaint?.samples || []).filter(s => "
                                 "s.room === room && s.phase === 'open-lane-change' && s.source === 'ro')", room)

        try:
            assert page.request.post(url + '/api/ui/preferences', data={'project_panel_width': 340}).ok
            page.add_init_script(f'({PROBE})(true)')
            _open_chat(page, url, width=1440)
            page.click('.nav-project-row[data-project-id="lane-probe"]')
            page.locator(f'#{room} .chat-effort-range[data-known="true"]').wait_for()
            lane = page.evaluate(LANE, [room, 'hidden'])
            page.wait_for_function(LANE_WRITTEN, arg=[room, lane])
            head.focus()
            page.keyboard.press('Enter')
            settle(True)
            facts['before'] = cap.evaluate(OPEN_CAPSULE)
            _phase(page, 'open-lane-change')
            facts['phase'] = 'open-lane-change'
            actual = page.evaluate(LANE, [room, 'scroll'])
            facts['widths'] = [lane, actual]
            page.wait_for_function(LANE_WRITTEN, arg=[room, actual])
            settle(True)
            frames = facts['beforePaint'] = open_frames()
            facts['after'] = cap.evaluate(OPEN_CAPSULE)
            page.locator(f'#{room} .chat-input-area').screenshot(path=str(dest.with_suffix('.png')))
            assert all(s['oneLine'] and s['contained'] and s['height'] <= s['line'] + 1 for s in frames), frames
            for state in (facts['before'], facts['after']):
                assert abs(state['panel'] - 340) < 1 and state['compose'] == state['reserve'], state
                assert state['expanded'] == 'true' and state['focusOnOption'] and state['optionNamePresent'], state
                assert state['options'] == 3 and state['tabbable'] > 0, state
                assert state['capsuleInside'] and state['stripInside'] and state['stripViewport'] > 0, state
            assert abs(facts['after']['fieldHeight'] - facts['before']['fieldHeight']) <= 1, facts
            assert abs(facts['before']['row'] - facts['after']['row'] - 2 * (actual - lane)) <= 1, facts
            facts['phase'] = 'closing'
            _phase(page, 'close-after-lane-change')
            page.keyboard.press('Escape')
            settle(False)
            closed = facts['closed'] = cap.evaluate(OPEN_CAPSULE)
            assert closed['focusOnHead'] and closed['tabbable'] == 0 and closed['expanded'] == 'false', closed
            assert closed['compose'] == closed['reserve'] and abs(closed['panel'] - 340) < 1, closed
            gap = ('no separate scrollbar-width change' if actual <= lane else
                   'no open-phase ResizeObserver sample' if not frames else None)
            facts.update(phase='measured', measurement='gap' if gap else 'observed', gaps=[gap] if gap else [])
        finally:
            if facts['phase'] == 'open-lane-change' and 'beforePaint' not in facts:
                try:
                    facts['beforePaint'] = open_frames()
                except PlaywrightError:
                    facts['beforePaint'] = None
            dest.write_text(json.dumps(facts, indent=2), encoding='utf-8')
            browser.close()


@pytest.mark.parametrize('engine', ['chromium', 'webkit'])
def test_d21_widgets_tablet_rtl(direct_server_with_data, engine, tmp_path):  # noqa: F811
    playwright = pytest.importorskip('playwright.sync_api')
    data = direct_server_with_data['data_dir']
    url = direct_server_with_data['url']
    widgets._write_skill(data)
    shots = producer_evidence_dir(tmp_path / 'evidence', 'd21-qualification')
    with playwright.sync_playwright() as pw:
        browser, context = widgets.launch(pw, engine, viewport={'width': 1024, 'height': 768}, has_touch=True)
        try:
            assert sys.platform == 'linux' and browser.browser_type.name == engine and browser.version
            (shots / f'engine-{engine}.json').write_text(json.dumps({'os': sys.platform, 'engine': engine,
                                                                   'version': browser.version}), encoding='utf-8')
            page = context.new_page()
            page.add_init_script(f'({widgets.MASONRY_INPUT})()')
            page.goto(url, wait_until='domcontentloaded')
            widgets.enable(page)
            page.goto(url + '#widgets', wait_until='domcontentloaded')
            page.reload(wait_until='domcontentloaded')
            widgets.open_widgets(page, click=False)
            for width, height in [(768, 1024), (1024, 768)]:
                page.set_viewport_size({'width': width, 'height': height})
                for theme in ('light', 'dark'):
                    page.evaluate("theme => { window.ouroTheme.set(theme); document.documentElement.dir = 'rtl'; }", theme)
                    label = f'{engine}-tablet-{width}x{height}-{theme}-rtl'
                    board = widgets._board_ready(page, label)
                    assert page.locator('html').get_attribute('dir') == 'rtl'
                    page.screenshot(path=str(shots / (label + '.png')))
                    widgets._assert_board_boxes(board['geometry'], label)
        finally:
            context.close()
            browser.close()
