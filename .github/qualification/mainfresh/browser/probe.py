"""Synthetic Main return measurement: load this checkout's SPA, replacing only its transport.

One browser at a time. Playwright routes see all app requests; there is no HTTP
server, database, model, or provider. The .invalid origin is virtual.
"""
from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import mimetypes
import os
import time
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

ORIGIN = 'https://main-fresh-probe.invalid'
HOST = urlsplit(ORIGIN).netloc
SCOPE = '0123456789abcdef'
DRAFT = 'Draft: add the map scale.'
ORIGINAL = 'The bridge opens Friday.'
CORRECTION = 'The bridge opens Monday.'
COUNT = 24  # history_id chat:23 is the already mounted row that is edited in place
# Default newest window of gateway/history.py, not the roomSocket frame bound.
DEFAULT_HUMAN, DEFAULT_PROGRESS = 150, 60
VIEWPORT = {'width': 1026, 'height': 629}
CASES = ('settings', 'hidden', 'blur', 'gap')
PROJECT = {'id': 'probe-survey', 'name': 'Map survey', 'chat_id': 7001, 'lifecycle': 'active'}
QUIZ = {'quiz_id': 'probe-question', 'question': 'Which path should the map show?',
        'options': [{'label': 'East'}, {'label': 'West'}], 'wait_for_answer': False}


def wall_ms():
    return time.time_ns() / 1_000_000


async def route_action(value):
    # Playwright's async channels have some fire-and-forget methods (send).
    if inspect.isawaitable(value):
        await value


def row(i, text, **facts):
    stamp = f'2026-09-28T12:00:{i:02d}Z'
    digest = hashlib.sha256(text.encode()).hexdigest()[:12]
    source = 'progress' if facts.get('is_progress') else 'chat'
    return {'chat_id': 1, 'role': 'assistant', 'text': text, 'ts': stamp, 'system_type': '',
            'is_progress': False, 'task_id': '', 'history_id': f'{source}:{i}',
            'history_position': {'source': source, 'offset': i}, 'row_address': f'row:1@{stamp}#{digest}', **facts}


def live_frame(saved):
    facts = dict(saved)
    hid = facts.pop('history_id')
    facts.pop('history_position')
    text = facts.pop('text')
    if facts.pop('msg_type', None) == 'quiz':
        facts.pop('quiz')
        return {**facts, **QUIZ, 'type': 'quiz'}
    return {**facts, 'type': 'chat', 'content': text, 'stored_history_id': hid}


def marker(key, saved):
    addr, history = saved['row_address'], saved['history_id']
    if key == 'question':
        card = f'[data-quiz-id="{QUIZ["quiz_id"]}"]'
        # For a quiz the canonical row can be the card or its wrapper (chat_decision.js).
        return {'key': key, 'address': addr, 'quizId': QUIZ['quiz_id'], 'text': saved['text'],
                'selector': f'{card} .chat-quiz-question',
                'canonical': f'[data-history-id="{history}"]'}
    match = f'[data-row-address="{addr}"], [data-history-id="{history}"], [data-stored-history-id="{history}"]'
    return {'key': key, 'address': addr, 'text': saved['text'],
            'selector': ', '.join(f'{part} .message' for part in match.split(', ')),
            'canonical': f'[data-history-id="{history}"]'}


class Fixture:
    def __init__(self, web, delay):
        self.web, self.delay = web, delay
        self.rows = [row(i, f'Notebook entry {i + 1:02d}. The next path is marked.') for i in range(COUNT - 1)]
        self.rows.append(row(COUNT - 1, ORIGINAL))
        self.seen = len(self.rows)
        self.fresh = False
        self.closed = False
        self.sockets = []
        self.requests = []
        self.wire = []
        self.blocked = []
        self.errors = []
        self.assets = {}
        self.gate = None
        self.edit_offset = None

    @property
    def visible_revision(self):
        # All synthetic chat rows are standalone; progress lives inside work cards.
        return sum(not r['is_progress'] for r in self.rows)

    def publish(self, items):
        self.edit_offset = self.rows[-1]['history_position']['offset']
        self.rows[-1] = row(COUNT - 1, CORRECTION)
        self.rows.extend(saved for _, saved in items)
        self.fresh = True

    async def socket(self, channel):
        if urlsplit(channel.url).netloc != HOST or urlsplit(channel.url).path != '/ws':
            self.blocked.append({'kind': 'foreign-websocket', 'host': urlsplit(channel.url).netloc})
            await route_action(channel.close(code=1000, reason='Probe has no external socket'))
            return
        self.wire.append({'kind': 'connect', 'open': not self.closed, 'wall_ms': wall_ms()})
        if self.closed:
            await route_action(channel.close(code=1000, reason='Controlled gap'))
            return
        self.sockets.append(channel)
        def outbound(text):
            try:
                kind = json.loads(text).get('type')
            except (TypeError, ValueError, AttributeError, UnicodeError):
                kind = None
            self.wire.append({'kind': 'client-frame', 'wall_ms': wall_ms(), 'type': kind})
        channel.on_message(outbound)
        await route_action(channel.send(json.dumps({'type': 'connection_profile', 'profile_scope': SCOPE})))

    async def history(self, q, record):
        frozen = list(self.rows)
        quotas = {'chat': min(1500, max(0, int(q.get('n_human', [DEFAULT_HUMAN])[0]))),
                  'progress': min(600, max(0, int(q.get('n_progress', [DEFAULT_PROGRESS])[0])))}
        cursor = q.get('cursor', [''])[0]
        coords = cursor.split(':')
        after = coords[0] == 'after'
        if (q.get('around') or (cursor and (len(coords) != 3 or coords[0] not in ('after', 'page', 'older')
                                                           or not all(c.isdecimal() for c in coords[1:])))):
            return 400, {'messages': [], 'has_more': True, 'next_cursor': cursor or None,
                         'window': {'complete': False, 'truncated_by': []}, 'reason_code': 'history_cursor_invalid'}
        streams = {source: [r for r in frozen if r['history_position']['source'] == source] for source in quotas}
        position = lambda r: r['history_position']['offset']
        upper = {source: position(rows[-1]) + 1 if rows else 0 for source, rows in streams.items()}
        ends = dict(zip(quotas, map(int, coords[1:]))) if cursor else upper
        # The HTTP-only edit cannot be represented as an append-only delta.
        if after and self.edit_offset is not None and ends['chat'] <= self.edit_offset + 1:
            record.update(fresh=self.fresh, reason_code='history_delta_reset')
            return 409, {'reason_code': 'history_delta_reset', 'detail': 'notes_changed'}
        selected, spans, lower = {}, {}, {}
        for source, rows in streams.items():
            part = [r for r in rows if (position(r) >= ends[source] if after else position(r) < ends[source])]
            chosen = part if after else part[-quotas[source]:] if quotas[source] else []
            lower[source] = ends[source] if after else position(chosen[0]) if len(chosen) < len(part) and chosen else 0
            spans[source] = ({'chain': 'dialog', 'from': lower[source], 'to': upper[source] if after else ends[source], 'gaps': []}
                             if quotas[source] else None)
            selected[source] = chosen
        messages = sorted(selected['chat'] + selected['progress'], key=position)
        revision = self.visible_revision
        record.update(rows=len(messages), revision=revision, fresh=self.fresh,
                      chat_rows=len(selected['chat']), progress_rows=len(selected['progress']),
                      progress_upper=upper['progress'], progress_from=lower['progress'])
        if self.fresh and not cursor and self.delay:
            if self.gate is None:
                self.gate = asyncio.Event()
                asyncio.get_running_loop().call_later(self.delay, self.gate.set)
            record['hold_enter_ms'] = wall_ms()
            await self.gate.wait()
            record['hold_exit_ms'] = wall_ms()
        # Only an older chat page can keep the ordinary history control alive.
        has_more = not after and bool(lower['chat'])
        truncated = ['page'] if coords[0] == 'older' else ['quota'] if not after and any(lower.values()) else []
        window = {'complete': not truncated, 'truncated_by': truncated}
        if selected['chat'] and coords[0] != 'older':
            window['latest_message'] = {'history_id': selected['chat'][-1]['history_id'], 'out_of_order': False}
        token = lambda kind, positions: f"{kind}:{positions['chat']}:{positions['progress']}"
        record.update(window_complete=window['complete'], truncated_by=truncated)
        return 200, {'messages': messages, 'has_more': has_more,
                     'next_cursor': token('older', lower) if has_more else None,
                     'page_cursor': None if after else token('page', ends),
                     'after_cursor': token('after', upper) if after or not cursor else None, 'window': window,
                     'profile_scope': SCOPE, 'coverage': {'v': 1, 'view': 'probe-main', 'upper': upper, 'spans': spans}}

    async def http(self, route):
        request = route.request
        u = urlsplit(request.url)
        if u.netloc != HOST or u.scheme != 'https':
            self.blocked.append({'kind': 'foreign-http', 'host': u.netloc, 'path': u.path})
            await route.abort()
            return
        path = u.path
        if request.method == 'GET' and (path == '/' or path.startswith('/static/')):
            file = (self.web / ('index.html' if path == '/' else unquote(path[len('/static/'):]))).resolve()
            if not file.is_relative_to(self.web) or not file.is_file():
                self.errors.append(f'Missing or out-of-tree static asset: {path}')
                await route.fulfill(status=404, body='Missing fixture asset')
                return
            mime = {'.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css'}.get(file.suffix)
            contents = file.read_bytes()
            digest = hashlib.sha256(contents).hexdigest()
            if self.assets.setdefault(path, digest) != digest:
                self.errors.append(f'Served asset changed during the scenario: {path}')
            if path == '/':
                # Reproduce only the document's profile proof (tests/test_subscription_setup_browser.py).
                # No substitution for any module, UI handler, styles or markup after the head stamp.
                contents = contents.replace(b'<head>', f'<head><meta name="ouroboros-chat-preview-scope" content="{SCOPE}">'.encode(), 1)
            await route.fulfill(content_type=mime or mimetypes.guess_type(file.name)[0] or 'application/octet-stream', body=contents)
            return
        q = parse_qs(u.query)
        record = {'path': path, 'method': request.method, 'query': q, 'start_ms': wall_ms()}
        self.requests.append(record)
        status, body = 200, {}
        if request.method == 'GET' and path == '/api/onboarding':
            await route.fulfill(status=204)
            record.update(status=204, end_ms=wall_ms())
            return
        if request.method == 'GET' and path == '/api/chat/history' and q.get('chat_id', ['1']) == ['1']:
            status, body = await self.history(q, record)
        elif request.method == 'GET' and path == '/api/state':
            revision = record['main_visible_revision'] = self.visible_revision
            body = {'sha': '', 'supervisor_ready': True, 'active_chat_activities': [], 'projects': [PROJECT],
                    'project_chat_ids': [PROJECT['chat_id']], 'main_visible_revision': revision,
                    'current_questions_complete': True, 'main_attention_complete': True, 'main_attention': [],
                    'current_questions': ([{**QUIZ, 'task_id': 'probe-question-task', 'quiz_state': 'open',
                                            'chat_id': 1, 'project_id': ''}] if self.fresh else [])}
        elif request.method == 'GET' and path == '/api/projects':
            body = {'projects': [PROJECT], 'complete': True, 'profile_scope': SCOPE}
        elif path == '/api/ui/preferences' and request.method in {'GET', 'POST'}:
            if request.method == 'POST':
                wanted = (request.post_data_json or {}).get('main_seen_revision')
                if type(wanted) is int:
                    record['main_seen_revision'] = wanted
                    self.seen = max(self.seen, min(self.visible_revision, wanted))
            body = {'main_seen_revision': self.seen, 'project_seen_revision': {}, 'read_ahead_revisions': {}}
        elif request.method == 'GET' and path == '/api/health':
            body = {'ok': True, 'version': 'probe'}
        elif request.method == 'GET' and path.startswith('/api/') and path != '/api/chat/history':
            record['stub_empty'] = True  # passive surface outside the measurement; no forwards
        else:
            status, body = 405, {'ok': False, 'error': 'Probe does not execute this request'}
            self.errors.append(f'Unexpected {request.method} {path}')
        encoded = json.dumps(body, ensure_ascii=False, separators=(',', ':')).encode()
        record.update(status=status, response_bytes=len(encoded), release_ms=wall_ms())
        try:
            headers = {'X-Mainfresh-Coverage': str(record['revision'])} if record.get('covering') else None
            await route.fulfill(status=status, content_type='application/json', body=encoded, headers=headers)
        except Exception as exc:
            record['route_error'] = str(exc)
        record['end_ms'] = wall_ms()


async def press(page, name):
    target = page.locator(f'#primary-sidebar [data-nav-page="{name}"]').first
    if await target.evaluate("el => Boolean(el.closest('[inert]'))"):
        await page.locator('[data-mobile-nav-toggle]:visible').first.click()
    await target.click()
    await page.locator(f'#page-{name}.active').wait_for(state='visible')
