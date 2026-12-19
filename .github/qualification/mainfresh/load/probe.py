"""Main return measurement on a ~2.2 MB synthetic page of the real web/.

Only the transport is modeled, at the virtual .invalid origin from browser/probe.py.
No installation, provider, live profile, or external HTTP/WS connection is needed.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / 'browser'))
import probe as base  # shared transport, bounded history and fixture wire shapes

DRAFT = base.DRAFT
TARGET = 2_200_000  # UTF-8 JSON, uncompressed, not wire bandwidth
TASKS = ('probe-notebook-east', 'probe-notebook-west')
PRIMARY = ('result', 'reply')
QUESTION_TASK = 'probe-question-task'
QUESTION_ID = base.QUIZ['quiz_id']
START = datetime(2026, 9, 28, 12, tzinfo=timezone.utc)
OBSERVER = (HERE / 'observe.js').read_text(encoding='utf-8')


def row(i, text, **facts):
    stamp = (START + timedelta(seconds=i)).isoformat().replace('+00:00', 'Z')
    digest = hashlib.sha256(text.encode()).hexdigest()[:12]
    return {**base.row(i, text, **facts), 'ts': stamp, 'row_address': f'row:1@{stamp}#{digest}'}


def progress(i, task, text):
    return row(i, text, task_id=task, is_progress=True, status='running')


def notebook(index, amount):
    # Mix short and long paragraphs, headings, Markdown, speaker roles and row sizes.
    # No remote images/assets. No secret or retained production material.
    first = f'Notebook entry {index + 1:02d}.\n\n'
    if amount <= len(first):
        return first.rstrip()[:amount]
    blocks = [first]
    left = amount - len(first)
    j = 0
    while left:
        stage = ('north route', 'east marker', 'river crossing', 'hill route', 'boundary marker')[j % 5]
        line = f'Entry {index + 1:02d}, note {j + 1:03d}. Survey team checked the **{stage}** and compared the map against three observations.'
        if j % 7 == 0:
            line = '\n### ' + line
        elif j % 5 == 0:
            line = '- ' + line + ' The marker remains in its original position.\n- The scale is written in the margin.'
        else:
            line += ' ' + ('The observer returned to the same viewing point. ' * (j % 5))
        block = line.rstrip() + '\n\n'
        blocks.append(block[:left])
        left -= min(left, len(block))
        j += 1
    return ''.join(blocks)


def make_page():
    # The same byte mix and row identities for every repetition and checkout.
    weights = [2, 33, 2, 67, 1, 96, 3, 26, 56, 1, 84, 12] * 4
    text_budget = TARGET - 19_000  # time/address fields and JSON escapes add overhead; report actual bytes
    total = sum(weights)
    history = []
    for i, weight in enumerate(weights):
        n = len(history)
        history.append(row(n, notebook(i, text_budget * weight // total),
                           role='user' if i % 4 == 0 else 'assistant'))
        if i in (9, 31):
            task = TASKS[i == 31]
            history.append(progress(len(history), task, f'Survey work {task}: checking the map scale.'))
    history.append(row(len(history), base.ORIGINAL))
    return history


def arrivals(count, noise):
    items = [('question', row(count, base.QUIZ['question'], task_id=QUESTION_TASK, msg_type='quiz',
                              quiz={**base.QUIZ, 'state': 'open', 'state_verified': True}))]
    for j in range(noise):
        i = count + len(items)
        items.append((f'noise:{j}', progress(i, TASKS[j % len(TASKS)],
                                            f'Survey telemetry {j + 1:03d}: comparing the next map segment.')))
        if noise == 510 and j == 507:
            # A saved-only step inside the expected tail, between live-backed
            # east steps 507 and 509. Replaying the socket by itself cannot show it.
            items.append(('saved-step', progress(i + 1, TASKS[0], 'Survey recovered step: checked the saved grid.')))
    n = count + len(items)
    items.extend([
        ('result', row(n, 'Map survey finished.', task_id='probe-finished', role='system',
                       system_type='project_completion_summary', project_id=base.PROJECT['id'],
                       project_name=base.PROJECT['name'], project_chat_id=base.PROJECT['chat_id'],
                       delivery_id='project-completion:probe-finished')),
        ('reply', row(n + 1, 'The north route is clear.')),
    ])
    return items


class Fixture(base.Fixture):
    def __init__(self, web, history, corrected, held, question_witness):
        super().__init__(web, 0)  # original gate held only cursorless GETs, not suitable here
        self.rows = list(history)
        self.seen = self.initial_revision = self.visible_revision
        self.corrected = corrected
        self.held = held
        self.release = asyncio.Event()
        self.waiting = asyncio.Event()
        self.open_clock = None
        self.question_witness = question_witness
        self.question = None
        self.question_answer = None

    def publish(self, items):
        self.edit_offset = self.rows[-1]['history_position']['offset']
        self.rows[-1] = self.corrected
        self.rows.extend(saved for _, saved in items)
        self.question = next(saved for key, saved in items if key == 'question')
        self.dialogue_ids = {saved['history_id'] for key, saved in items if key in ('reply', 'result')}
        self.fresh = True  # no await in publication: next history snapshot sees one revision

    async def http(self, route):
        request = route.request
        target = base.urlsplit(request.url)
        if not (self.question_witness and target.scheme == 'https' and target.netloc == base.HOST):
            return await super().http(route)
        if request.method == 'GET' and target.path == f'/api/tasks/{QUESTION_TASK}' and self.question:
            quiz = {**base.QUIZ, 'state': 'open', 'asked_at': self.question['ts'], **(self.question_answer or {})}
            await route.fulfill(json={'task_id': QUESTION_TASK, 'profile_scope': base.SCOPE,
                'owner_quiz': {QUESTION_ID: quiz}, 'question_rooms': {QUESTION_ID: {
                    'state': 'known', 'chat_id': 1, 'project_id': '', 'row_address': self.question['row_address']}}})
            return
        if request.method != 'POST' or target.path != '/api/decisions':
            return await super().http(route)
        body = request.post_data_json
        accepted = (isinstance(body, dict) and set(body) == {'request_id', 'decision_id', 'option_index'}
                    and isinstance(body['request_id'], str) and bool(body['request_id'])
                    and body['decision_id'] == f'quiz:{QUESTION_TASK}:{QUESTION_ID}'
                    and type(body['option_index']) is int and body['option_index'] == 0
                    and self.waiting.is_set() and not self.release.is_set() and self.question_answer is None)
        self.requests.append({'path': target.path, 'method': 'POST', 'accepted': accepted,
                              'while_history_held': not self.release.is_set(), 'body': body})
        if not accepted:
            self.errors.append('Unexpected synthetic decision POST')
            await route.fulfill(status=400, json={'ok': False})
            return
        self.question_answer = {'state': 'answered', 'answered_index': 0}
        await route.fulfill(json={'ok': True, **self.question_answer})

    async def history(self, q, record):
        status, body = await super().history(q, record)
        # All valid Main history modes can carry the measured rows, not just full/newest.
        # Capture the exact representation at request start; earlier replies remain stale.
        if status == 200 and record['fresh']:
            messages = body['messages']
            record['covering'] = (self.corrected in messages and self.dialogue_ids <= {r['history_id'] for r in messages}
                                  and body['window'].get('latest_message', {}).get('history_id') == messages[-1]['history_id'])
        if status == 200 and record['fresh'] and self.held and not self.release.is_set():
            record['hold_enter_ms'] = base.wall_ms()
            self.waiting.set()
            await self.release.wait()
            record['hold_exit_ms'] = base.wall_ms()
        return status, body

    def open_gate(self):
        self.open_clock = base.wall_ms()
        self.release.set()


class BrowserMeter:
    """Sample only browser descendants of the Playwright driver this runner started."""
    def __init__(self, ps, driver, period_ms):
        self.ps, self.driver = ps, driver
        self.interval = period_ms / 1000
        self.started_at = time.time()
        self.first = True
        self.previous = {}
        self.keys = set()
        self.peak = None
        self.cpu = 0.0
        self.samples = 0
        self.read_gaps = 0
        self.by_phase = defaultdict(lambda: {'samples': 0, 'peak_rss_bytes': None, 'cpu_s_lower_bound': 0.0})
        self.phase = 'load'

    def sample(self):
        try:
            processes = self.driver.children(recursive=True)
        except self.ps.Error:
            self.read_gaps += 1
            return
        current = {}
        rss = 0
        for proc in processes:
            try:
                with proc.oneshot():
                    key = (proc.pid, proc.create_time())
                    value = proc.memory_info().rss
                    cpu = proc.cpu_times()
            except self.ps.Error:
                self.read_gaps += 1
                continue
            rss += value
            current[key] = cpu.user + cpu.system
        if not current:
            self.read_gaps += 1
            return
        delta = 0 if self.first else sum(max(0, cpu - self.previous[key]) if key in self.previous
                                        else cpu if key not in self.keys and key[1] >= self.started_at else 0
                                        for key, cpu in current.items())
        self.first = False
        self.keys.update(current)
        self.previous = current
        self.cpu += delta
        self.peak = rss if self.peak is None else max(self.peak, rss)
        self.samples += 1
        phase = self.by_phase[self.phase]
        phase['samples'] += 1
        phase['cpu_s_lower_bound'] += delta
        phase['peak_rss_bytes'] = max(rss, phase['peak_rss_bytes'] or 0)

    async def poll(self, done):
        while not done.is_set():
            self.sample()
            try:
                await asyncio.wait_for(done.wait(), timeout=self.interval)
            except asyncio.TimeoutError:
                pass

    def result(self):
        return {'state': 'sampled' if self.samples else 'no_sample', 'period_ms': self.interval * 1000,
                'samples': self.samples, 'read_gaps': self.read_gaps, 'process_identities': len(self.keys),
                'peak_rss_bytes': self.peak, 'cpu_s_lower_bound': round(self.cpu, 4) if self.samples else None,
                'phases': dict(self.by_phase)}


def ms(value, anchor):
    return round(value - anchor, 2) if value is not None and anchor is not None else None


def summarize(fixture, trace, snap, gate, input_probe):
    ret = trace['returning']
    origin = trace['timeOrigin']
    wall_return = origin + ret
    phase = lambda t: ('before-away' if t < snap['away-start']['wall_ms'] else 'away' if t < wall_return
                       else 'return-unheld' if fixture.open_clock is None
                       else 'return-held' if t < fixture.open_clock else 'after-release')
    requests = [r for r in fixture.requests if r['path'] == '/api/chat/history']
    history = [{**r, 'phase': phase(r['start_ms']), 'from_return_ms': ms(r['start_ms'], wall_return),
                'release_from_return_ms': ms(r.get('release_ms'), wall_return)} for r in requests]
    timings = {}
    for key, observed in trace['first']['markers'].items():
        readable = observed['readable']
        timings[key] = {'attached_from_return_ms': ms(observed['attached'], ret),
                        'visible_from_return_ms': ms(readable, ret),
                        'away_visible_from_return_ms': ms(observed['awayReadable'], ret),
                        'visible_before_release': gate is not None and readable is not None and readable <= gate['t'],
                        'visible_at_gate': gate['markers'][key]['readable'] if gate else None}
    observed = trace['first']
    joint, away_joint = observed['joint'], observed['awayJoint']
    statuses = [e for e in trace['timeline'] if e['kind'] == 'status' and e['t'] >= ret]
    updating = next((e['t'] for e in statuses if e['tone'] == 'updating'), None)
    ended = next((e['t'] for e in statuses if updating is not None and e['t'] > updating and e['tone'] != 'updating'), None)
    readable_updating = next((e['t'] for e in statuses if e['tone'] == 'updating' and e['readable']), None)
    return {'markers': timings, 'first_main_from_return_ms': ms(observed['main'], ret),
            'canonical_edit_from_return_ms': ms(observed['canonical'], ret),
            'joint_from_return_ms': ms(joint['t'], ret) if joint else None,
            'joint_before_release': bool(gate and joint and ret <= joint['t'] <= gate['t']),
            'away_joint_from_return_ms': ms(away_joint['t'], ret) if away_joint else None,
            'gate_from_return_ms': ms(gate['t'], ret) if gate else None, 'updating_from_return_ms': ms(updating, ret),
            'readable_updating_from_return_ms': ms(readable_updating, ret),
            'updating_end_from_return_ms': ms(ended, ret), 'first_updating_interval_ms': ms(ended, updating),
            'history_count_by_phase': {p: sum(r['phase'] == p for r in history)
                                       for p in ('before-away', 'away', 'return-held', 'after-release', 'return-unheld')},
            'history': history, 'main_seen_posts': [r for r in fixture.requests if 'main_seen_revision' in r],
            'api_requests_by_path': {p: sum(r['path'] == p for r in fixture.requests) for p in sorted({r['path'] for r in fixture.requests})},
            'mutations_while_away': snap['away-after-arrivals']['mutations'] - snap['away-start']['mutations'],
            'input': input_probe}


async def gauge_input(page):
    # No submission. Preserve the original draft after a real Playwright-generated key.
    editor = page.locator('#chat-input')
    await editor.focus()
    await editor.evaluate('el => el.setSelectionRange(el.value.length, el.value.length)')
    start = await page.evaluate('window.__mainLoad.armInput()')
    host_start = time.perf_counter()
    await editor.press('x')
    command_ms = round((time.perf_counter() - host_start) * 1000, 2)
    try:
        await page.wait_for_function('() => Number.isFinite(window.__mainLoad.input()?.raf)', timeout=1_500)
    except Exception:
        pass
    event = await page.evaluate('window.__mainLoad.input()')
    after = await editor.input_value()
    await editor.press('Backspace')
    return {'input_command_ms': command_ms, 'one_character_inserted': after == DRAFT + 'x',
            'draft_restored': await editor.input_value() == DRAFT,
            'input_event_trusted': event.get('trusted') if event else None,
            'browser_arm_to_input_ms': ms(event.get('t'), start) if event else None,
            'input_to_next_raf_ms': ms(event.get('raf'), event.get('t')) if event else None}


async def witness_question(page, fixture, capture):
    # Only the live question was sent. Both ordinary replies and the edit are
    # absent until the fixture releases history, which it does after this check.
    await asyncio.wait_for(fixture.waiting.wait(), timeout=5)
    frame = await page.wait_for_function('() => window.__mainLoad.questionFrame()', timeout=5_000)
    first = await frame.json_value()
    await capture('question')
    await page.mouse.click(first['x'], first['y'])
    card = page.locator(f'#chat-messages [data-quiz-id="{QUESTION_ID}"][data-state="answered"]')
    await card.locator('.chat-quiz-option.chosen').get_by_text('East', exact=True).wait_for(timeout=6_000)
    await capture('answered')
    return {'first_frame': first, 'click': await page.evaluate('window.__mainLoad.questionClick()'),
            'decisions': [r for r in fixture.requests if r['path'] == '/api/decisions'],
            'released_before_observation': fixture.release.is_set(),
            'fresh_history_released': any(r['path'] == '/api/chat/history' and r.get('fresh')
                                          and r.get('release_ms') is not None for r in fixture.requests),
            'fresh_ack_dispatched': any(a['revision'] > fixture.initial_revision for a in
                                       await page.evaluate('window.__mainLoad.record().acknowledgements')),
            'fresh_read_credit': fixture.seen > fixture.initial_revision}


async def scenario(browser, web, args, case, output, rep, meter, resource_note, history):
    begun = time.perf_counter()
    corrected = row(len(history) - 1, base.CORRECTION)
    fixture = Fixture(web, history, corrected, not args.unheld, args.question_witness)
    events = arrivals(len(history), args.noise)
    markers = [base.marker(key, saved) for key, saved in events if key in ('question', *PRIMARY)]
    overflow = args.noise == 510 and case == 'settings' and not args.unheld
    expand_timeline = args.expanded_timeline or overflow
    save_frames = (args.screenshots or overflow) and rep == 1
    observe = {'markers': markers, 'draft': DRAFT, 'corrected': base.CORRECTION,
               'correctionId': corrected['history_id'], 'noiseAddresses': [v['row_address'] for k, v in events if k.startswith('noise:')],
               'taskIds': list(TASKS), 'questionProbe': args.question_witness,
               'timelineTask': TASKS[0] if expand_timeline else None}
    snap = {}
    result = {'case': case, 'repeat': rep, 'snapshots': snap, 'errors': fixture.errors, 'blocked': fixture.blocked,
              'requested_hold_s': args.hold_seconds, 'unheld': args.unheld, 'noise_sent': 0,
              'phase_clocks_ms': {}, 'static_sha256': fixture.assets}
    context = None
    page = None
    done = asyncio.Event()
    sampler = asyncio.create_task(meter.poll(done)) if meter else None
    if meter:
        meter.sample()

    async def take(name):
        snap[name] = {**await page.evaluate('window.__mainLoad.snapshot()'), 'wall_ms': base.wall_ms()}
        return snap[name]

    def stage(name):
        result['phase_clocks_ms'][name] = base.wall_ms()
        if meter:
            meter.phase = name

    async def capture(name):
        await page.screenshot(path=str(output / f'{case}-{rep:03d}-{name}.png'), scale='css', timeout=3_000)

    try:
        context = await browser.new_context(viewport=args.viewport, color_scheme=args.theme, service_workers='block',
                                            locale='en-US', has_touch=False, accept_downloads=False)
        await context.route('**/*', fixture.http)
        await context.route_web_socket('**/*', fixture.socket)
        page = await context.new_page()
        page.set_default_timeout(10_000)
        page.on('pageerror', lambda error: fixture.errors.append(str(error)))
        page.on('console', lambda msg: fixture.errors.append(msg.text) if msg.type == 'error' else None)
        await page.goto(base.ORIGIN + '/', wait_until='domcontentloaded', timeout=25_000)
        await page.locator('#chat-messages[data-history-hydrated=true]').wait_for(timeout=25_000)
        await page.wait_for_function('scope => window.__ouroWs.servingProfileScope() === scope', arg=base.SCOPE)
        await page.locator('#chat-input').fill(DRAFT)
        await page.evaluate(OBSERVER, observe)
        if expand_timeline:
            card = page.locator(f'#chat-messages .chat-live-card[data-task-id="{TASKS[0]}"]')
            await card.locator('[data-live-disclosure]').click()
            await card.locator('[data-live-timeline] .chat-live-line').first.wait_for(state='visible')
            # Merely writing scrollTop preserves the previous reading intent. Choose follow in the real UI.
            await page.locator('#page-chat .chat-scroll-bottom-btn.visible').click()
        await page.wait_for_function('() => window.__mainLoad.snapshot().bottomGap <= 3', timeout=3_000)
        before = await take('before')
        initial = [r for r in fixture.requests if r['path'] == '/api/chat/history' and r.get('revision') == fixture.initial_revision
                   and not r.get('fresh') and r.get('rows') == len(history) and r.get('end_ms') is not None]
        result['initial_full_page_bytes'] = next((r['response_bytes'] for r in initial), None)
        assert 2_100_000 <= (result['initial_full_page_bytes'] or 0) <= 2_300_000, 'Wrong initial page byte size'
        assert before['correction'] == base.ORIGINAL and not any(v['copies'] for v in before['markers'].values()), 'Wrong initial page contents'
        assert any(before['taskCards'].values()), 'No fixture task card mounted'
        assert before['main'] and not before['hidden'] and before['connected'], 'Invalid initial room/socket'
        assert [before['width'], before['height']] == [args.viewport['width'], args.viewport['height']], 'Effective CSS viewport changed'
        assert before['theme'] == args.theme, 'Effective theme differs from measurement input'
        if args.viewport['width'] < 720:
            assert before['layout'] == 'stack', 'Narrow arm did not exercise the drawer layout'

        if case == 'settings':
            await base.press(page, 'settings')
        elif case == 'blur':
            await page.evaluate('window.__mainLoad.focus(true)')
        else:
            await page.evaluate('window.__mainLoad.visibility(true)')
        await page.evaluate('window.__mainLoad.markAway()')
        stage('away')
        away = await take('away-start')
        away_state = {'settings': away['settings'] and not away['hidden'] and not away['main'],
                      'hidden': away['hidden'] and away['main'], 'gap': away['hidden'] and away['main'],
                      'blur': away['main'] and not (away['hidden'] or away['focused'])}
        assert away_state[case], 'Away stimulus did not establish the requested DOM state'

        if case == 'gap':
            fixture.closed = True
            await base.route_action(fixture.sockets[-1].close(code=1000, reason='Controlled missing frames'))
            await page.wait_for_function('() => !window.__ouroWs.isConnected()')
        fixture.publish(events)
        result['initial_revision'] = fixture.initial_revision
        result['published_revision'] = fixture.visible_revision
        result['published_wall_ms'] = base.wall_ms()
        if case != 'gap':
            active = fixture.sockets[-1]
            for key, saved in events:
                if key == 'saved-step' or args.question_witness and key != 'question':
                    continue
                fixture.wire.append({'kind': 'send', 'key': key, 'wall_ms': base.wall_ms()})
                await base.route_action(active.send(json.dumps(base.live_frame(saved))))
                if key.startswith('noise:'):
                    result['noise_sent'] += 1
            await page.wait_for_function('count => window.__mainLoad.receivedCount() === count', arg=1 if args.question_witness else 3)
        await asyncio.sleep(args.away)
        await take('away-after-arrivals')

        stage('return-unheld' if args.unheld else 'return-held')
        if case == 'settings':
            await base.press(page, 'chat')  # observer marks capture-phase click, before application handler
        elif case == 'blur':
            await page.evaluate('window.__mainLoad.focus(false)')
        else:
            if case == 'gap':
                fixture.closed = False
            await page.evaluate('window.__mainLoad.visibility(false)')
        await page.wait_for_function('() => window.__mainLoad.firstMain() !== null')
        await take('first-return-observed')
        if args.question_witness:
            result['question_witness'] = witness = await witness_question(page, fixture, capture)
            trace = await page.evaluate('window.__mainLoad.record()')
            click = witness['click'] or {}
            delivered = trace['received']
            result['browser'] = trace
            result['measurement_valid'] = (
                len(delivered) == 1 and delivered[0]['key'] == 'question' and delivered[0]['settings']
                and delivered[0]['profile'] == base.SCOPE and delivered[0]['socket'] == before['socket']
                and delivered[0]['t'] <= trace['returning'] <= witness['first_frame']['t'] <= click.get('t', -1)
                and click.get('trusted') is True and click.get('onProvenOption') is True and bool(click.get('joint'))
                and len(witness['decisions']) == 1 and witness['decisions'][0]['accepted'] is True
                and not any(witness[k] for k in ('released_before_observation', 'fresh_history_released',
                                                'fresh_ack_dispatched', 'fresh_read_credit'))
                and not any(e['kind'] == 'client-frame' and e['type'] in {'chat', 'command', 'quiz_answer'} for e in fixture.wire)
                and not (fixture.errors or fixture.blocked))
            return result

        gate = None
        if not args.unheld:
            # Let the browser draw while *all* fresh answers are held. Require proof
            # the fixture caught a real request; a gate never used is no negative control.
            await asyncio.sleep(args.hold_seconds or args.sample_ms / 1000)
            if not fixture.waiting.is_set():
                try:
                    await asyncio.wait_for(fixture.waiting.wait(), timeout=7 if case == 'gap' else 2)
                except asyncio.TimeoutError:
                    pass
            if save_frames:
                await capture('held')
            # This browser sample precedes actual Python gate opening. Comparing
            # frame/ACK times to it requires no wall-clock conversion.
            gate = snap['before-release'] = await page.evaluate('window.__mainLoad.gateSnapshot()')
            result['gate_browser_t'] = gate['t']
            result['hold_observed'] = fixture.waiting.is_set()
            result['http_released_before_gate'] = [r for r in fixture.requests if r['path'] == '/api/chat/history'
                                                      and r.get('fresh') and r.get('status') == 200 and r.get('release_ms') is not None]
            assert not result['http_released_before_gate'], 'Fresh HTTP escaped before controlled release'
            assert gate['correction'] == base.ORIGINAL, 'HTTP-only correction appeared before release'
            fixture.open_gate()
            result['gate_wall_ms'] = fixture.open_clock
            stage('after-release')
        try:
            await page.wait_for_function('() => window.__mainLoad.settled()', timeout=15_000)
        except Exception as exc:
            result['reconcile_wait_error'] = str(exc)
        try:
            await page.wait_for_function('rev => window.__mainLoad.acknowledged(rev)',
                                         arg=result['published_revision'], timeout=6_000)
        except Exception as exc:
            result['ack_wait_error'] = str(exc)
        # Do not move the viewport before measuring the passive return and the
        # resulting read credit. Typing is a separate real-gesture check.
        await asyncio.sleep(.9)
        after = await take('after')
        trace = await page.evaluate('window.__mainLoad.record()')
        if save_frames:
            await capture('after')
        stage('input')
        input_probe = await gauge_input(page)
        received = trace['received']
        first_socket = before['socket']
        path_seen = lambda r: {'settings': r['settings'] and not (r['hidden'] or r['main']),
                               'hidden': r['hidden'] and r['main'],
                               'blur': r['main'] and not (r['focused'] or r['hidden'])}[case]
        valid = after['main'] and not after['hidden'] and after['connected'] and (
            not received and after['socket'] != first_socket
            and any(e['kind'] == 'transport-close' for e in trace['timeline'])
            and any(e['kind'] == 'transport-open' and e['socket'] == after['socket'] for e in trace['timeline'])
            if case == 'gap' else
            len(received) == 3 and after['socket'] == first_socket
            and all(r['socket'] == first_socket and r['profile'] == base.SCOPE and r['t'] < trace['returning']
                    and path_seen(r) for r in received))
        wire_no_submit = not any(e['kind'] == 'client-frame' and e['type'] in {'chat', 'command', 'quiz_answer'} for e in fixture.wire)
        result.update(browser=trace, valid_stimulus=bool(valid), final_seen_revision=fixture.seen,
                      state_revisions=[r['main_visible_revision'] for r in fixture.requests if 'main_visible_revision' in r],
                      integrity={'draft_kept': after['draftKept'] and input_probe['draft_restored'],
                                 'one_canonical_copy_each': all(m['copies'] == m['canonicalCopies'] == 1 for m in after['markers'].values()),
                                 'http_only_edit_painted': after['correction'] == base.CORRECTION,
                                 'no_artificial_hold': not args.unheld or not any('hold_enter_ms' in r for r in fixture.requests),
                                 'no_submission': wire_no_submit,
                                 'noise_received': case == 'gap' or trace['noiseReceived'] == args.noise},
                      timing=summarize(fixture, trace, snap, gate, input_probe))
        if case == 'gap':
            # In this counterfactual neither path is allowed to reveal the two measured rows early.
            result['integrity']['no_early_gap_text'] = not any(result['timing']['markers'][k]['visible_before_release'] for k in PRIMARY)
        result['measurement_valid'] = bool(valid) and all(result['integrity'].values()) and not (fixture.errors or fixture.blocked)
        result['both_visible_before_release'] = result['timing']['joint_before_release']
        result['both_visible_at_gate'] = bool(gate and gate['focused'] and gate['operable']
                                             and all(gate['markers'][k]['readable'] for k in PRIMARY))
    except Exception as exc:
        result['interrupted'] = str(exc)
        result['measurement_valid'] = False
        # Keep diagnostics even when the candidate no longer renders the baseline markers.
        if page and not page.is_closed():
            try:
                result['browser'] = await page.evaluate('window.__mainLoad?.record() ?? null')
            except Exception:
                pass
    finally:
        done.set()
        if sampler:
            await sampler
            meter.sample()
        result['browser_resources'] = meter.result() if meter else {'state': resource_note}
        if fixture.held and not fixture.release.is_set():
            fixture.open_gate()  # unblock outstanding route handlers before closing our context
        if context:
            try:
                await context.close()
            except Exception as exc:
                result['context_close_error'] = str(exc)
                result['measurement_valid'] = False
        result['elapsed_s'] = round(time.perf_counter() - begun, 3)
        if not result['measurement_valid']:
            result['failed_api_requests'] = fixture.requests
        result['transport'] = [e for e in fixture.wire if e['kind'] != 'send' or not e['key'].startswith('noise:')]
    return result


def stats(xs):
    xs = sorted(x for x in xs if x is not None)
    return {'n': len(xs), 'median': round(statistics.median(xs), 3) if xs else None,
            'p90_nearest_rank': round(xs[math.ceil(.9 * len(xs)) - 1], 3) if xs else None}


def group(results):
    valid = [r for r in results if r['measurement_valid']]
    if any('question_witness' in r for r in results):
        return {'total': len(results), 'valid': len(valid)}
    metrics = {key: stats([r['timing'][key] for r in valid]) for key in (
        'first_main_from_return_ms', 'canonical_edit_from_return_ms', 'gate_from_return_ms',
        'joint_from_return_ms', 'away_joint_from_return_ms', 'readable_updating_from_return_ms',
        'first_updating_interval_ms', 'mutations_while_away')}
    metrics.update({f'{k}_visible_from_return_ms': stats([r['timing']['markers'][k]['visible_from_return_ms'] for r in valid]) for k in PRIMARY})
    metrics['browser_tree_peak_rss_bytes'] = stats([r['browser_resources'].get('peak_rss_bytes') for r in valid])
    metrics['browser_tree_cpu_s_lower_bound'] = stats([r['browser_resources'].get('cpu_s_lower_bound') for r in valid])
    metrics['input_to_next_raf_ms'] = stats([r['timing']['input']['input_to_next_raf_ms'] for r in valid])
    return {'total': len(results), 'valid': len(valid), 'both_visible_before_release': sum(r['both_visible_before_release'] for r in valid),
            'both_visible_at_gate': sum(r['both_visible_at_gate'] for r in valid), 'metrics': metrics}


async def run(args, output, scratch):
    from playwright.async_api import async_playwright
    parent = ps = None
    child_before = set()
    if not args.no_resources:
        try:
            import psutil as ps
        except ImportError:
            pass
        else:
            try:
                parent = ps.Process(os.getpid())
                child_before = {(p.pid, p.create_time()) for p in parent.children()}
            except (ps.Error, OSError):
                parent = None
    resource_note = 'disabled' if args.no_resources else 'psutil_unavailable' if ps is None else 'driver_not_proven'
    fixture_page = make_page()
    groups, errors = {}, {}
    async with async_playwright() as pw:
        driver = None
        if parent:
            try:
                new = [p for p in parent.children() if (p.pid, p.create_time()) not in child_before]
                identified = [p for p in new if any('run-driver' == arg for arg in p.cmdline()[1:])]
                driver = identified[0] if len(identified) == 1 else None
            except ps.Error:
                driver = None
        engines = ('chromium', 'webkit') if args.engine == 'both' else (args.engine,)
        for engine in engines:
            target = output / engine
            target.mkdir()
            grouped = defaultdict(list)
            groups[engine] = grouped
            browser = None
            try:
                browser = await getattr(pw, engine).launch(headless=True, timeout=20_000, downloads_path=str(scratch))
                with (target / 'repeats.jsonl').open('x', encoding='utf-8') as out:
                    for rep in range(1, args.repeats + 1):
                        for case in args.case:
                            measured = BrowserMeter(ps, driver, args.resource_interval_ms) if driver else None
                            result = await scenario(browser, args.repo / 'web', args, case, target, rep, measured,
                                                    resource_note, fixture_page)
                            out.write(json.dumps(result, ensure_ascii=False, separators=(',', ':')) + '\n')
                            out.flush()
                            grouped[case].append(result)
                            print(f'{engine:8} {case:9} {rep:3}: valid={result["measurement_valid"]} '
                                  f'early={result.get("both_visible_before_release")} {result["elapsed_s"]:.2f}s', flush=True)
            except Exception as exc:
                errors[engine] = str(exc)
            finally:
                if browser:
                    await browser.close()
                    try:
                        await asyncio.wait_for(browser_disconnected(browser), timeout=1)
                    except asyncio.TimeoutError:
                        errors[engine] = 'Browser disconnection after owned close was not observed'
    return {'engines': {e: {c: group(g) for c, g in cs.items()} for e, cs in groups.items()}, 'engine_errors': errors}


async def browser_disconnected(browser):
    while browser.is_connected():
        await asyncio.sleep(.05)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True, help='explicit local checkout from which to serve real web/')
    parser.add_argument('--label', required=True, help='run label (for example baseline-13a088c5)')
    parser.add_argument('--engine', choices=('chromium', 'webkit', 'both'), default='both')
    parser.add_argument('--case', choices=base.CASES, action='append', help='repeat; default: settings, hidden, blur, gap')
    parser.add_argument('--repeats', type=int, default=1, help='serial fresh contexts per case and engine')
    parser.add_argument('--viewport', default='1026x629', help='effective CSS pixels, no further zoom')
    parser.add_argument('--theme', choices=('light', 'dark'), default='dark')
    parser.add_argument('--output', type=Path, help='new output directory outside any worktree (default: private system temp)')
    parser.add_argument('--away', type=float, default=.3, help='minimum seconds after the last injected frame before returning')
    parser.add_argument('--sample-ms', type=int, default=1000, help='allow this long for visible text while the HTTP gate is closed')
    release = parser.add_mutually_exclusive_group()
    release.add_argument('--hold-12s', dest='hold_seconds', action='store_const', const=12, default=0,
                         help='minimum hold after the first sampled Main frame on return')
    release.add_argument('--unheld', action='store_true', help='serve all history immediately; no gating, including on return')
    parser.add_argument('--noise', type=int, default=0, help='additional progress frames ahead of the measured result and reply')
    parser.add_argument('--question-witness', action='store_true', help='separate held Settings return; deliver only the question over WS and answer it using the synthetic fixture')
    parser.add_argument('--expanded-timeline', action='store_true', help='open the synthetic work timeline before the 490-progress Settings arm')
    parser.add_argument('--resource-interval-ms', type=int, default=250, help='sample own browser process tree, psutil only')
    parser.add_argument('--no-resources', action='store_true')
    parser.add_argument('--screenshots', action='store_true', help='two CSS-size images per selected case/engine, first repeat only; adds measurement overhead')
    args = parser.parse_args()
    try:
        width, height = (int(x) for x in args.viewport.lower().split('x'))
        if not (320 <= width <= 2_560 and 450 <= height <= 1_440):
            raise ValueError
    except ValueError:
        parser.error('use --viewport WxH (width 320–2560, height 450–1440)')
    args.viewport = {'width': width, 'height': height}
    args.case = args.case or ('settings', 'hidden', 'blur', 'gap')
    args.repo = args.repo.resolve()
    if not (args.repo / 'web' / 'index.html').is_file():
        parser.error('--repo must be a local checkout with web/index.html')
    if not (1 <= args.repeats <= 200 and 0 <= args.noise <= 2000 and .05 <= args.away <= 120
            and 50 <= args.sample_ms <= 3_000 and 100 <= args.resource_interval_ms <= 5_000):
        parser.error('repeats 1–200, noise 0–2000, away .05–120, sample-ms 50–3000, resource interval 100–5000')
    if len(set(args.case)) != len(args.case):
        parser.error('no duplicate cases; use --repeats')
    if args.question_witness and (args.case != ['settings'] or args.unheld or args.hold_seconds or args.noise):
        parser.error('--question-witness requires Settings, the default hold and no additional progress')
    if args.expanded_timeline and (args.case != ['settings'] or args.unheld or args.noise != 490):
        parser.error('--expanded-timeline belongs to the 490-progress held Settings arm')

    target = (args.output or Path(tempfile.gettempdir())).resolve()
    if any((p / '.git').exists() or (p / '.git').is_symlink() for p in (target, *target.parents)):
        parser.error('--output and scratch must be outside Git checkouts')
    if args.output:
        target.mkdir(mode=0o700)  # never mix two receipts
        output = target
    else:
        output = Path(tempfile.mkdtemp(prefix='main-fresh-', dir=target))
    # Locate existing downloaded engines before isolating HOME; never install dependencies.
    home = Path.home()
    cache = (home / 'Library' / 'Caches' / 'ms-playwright' if sys.platform == 'darwin' else
             Path(os.environ.get('LOCALAPPDATA', home / 'AppData' / 'Local')) / 'ms-playwright' if os.name == 'nt' else
             Path(os.environ.get('XDG_CACHE_HOME', home / '.cache')) / 'ms-playwright')
    os.environ.setdefault('PLAYWRIGHT_BROWSERS_PATH', str(cache))
    for name in tuple(os.environ):
        if name.startswith(('OUROBOROS_', 'OPENAI_', 'OPENROUTER_', 'ANTHROPIC_', 'GOOGLE_', 'GITHUB_', 'CLAUDEXOR_')):
            os.environ.pop(name, None)
    for name in ('NODE_OPTIONS', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy'):
        os.environ.pop(name, None)
    print(f'Private output: {output}', flush=True)
    config = {**vars(args), 'repo': str(args.repo), 'output': str(output), 'sources_sha256': {
        f'{p.parent.name}/{p.name}': hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (HERE / 'probe.py', HERE / 'observe.js', HERE.parent / 'browser' / 'probe.py')}}
    summary = {'configuration': config}
    try:
        with tempfile.TemporaryDirectory(prefix='scratch-', dir=output) as temp:
            os.environ.update(dict.fromkeys(('TMPDIR', 'TEMP', 'TMP', 'HOME', 'USERPROFILE', 'XDG_CACHE_HOME',
                                             'XDG_CONFIG_HOME', 'XDG_DATA_HOME'), temp))
            summary.update(asyncio.run(run(args, output, Path(temp))))
    except Exception as exc:
        summary['engine_errors'] = {'setup': str(exc)}
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return int(bool(summary.get('engine_errors')) or not summary.get('engines') or
               any(cs.get(c, {}).get('valid') != args.repeats for cs in summary['engines'].values() for c in args.case))


if __name__ == '__main__':
    raise SystemExit(main())
