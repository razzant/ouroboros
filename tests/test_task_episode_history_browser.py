"""Physical episode disclosures through the real chat consumer; synthetic HTTP/WS only."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import asyncio
import json
import hashlib
import mimetypes
import os
from pathlib import Path
import threading
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest

from tests.ui_console_errors import PageErrors

ROOT = Path(__file__).resolve().parents[1]
T = '2026-10-17T08:00:00Z'
HTML = '''<!doctype html><html data-theme="light"><head><meta charset="utf-8">
<link rel="stylesheet" href="/web/ui.css"><link rel="stylesheet" href="/web/style.css">
<style>html,body,#mount{height:100%;margin:0}</style></head><body><div id="mount"></div>
<script type="module">
import {createChatInstance} from '/web/modules/chat.js';
const handlers=new Map(),sent=[];window.fixture={handlers,sent};
fixture.instance=createChatInstance({ws:{on(t,f){handlers.set(t,f);return()=>handlers.delete(t)},
isConnected:()=>true,send(v){sent.push(v);return {status:'sent'}}},
state:{activePage:'chat',projectChatIds:new Set(PROJECT_CHATS),unreadCount:0},updateUnreadBadge(){},
chatId:ROOM_CHAT,idPrefix:'chat',mountEl:document.getElementById('mount'),
stateSnapshots:{begin:()=>({generation:1,requestedAt:Date.now()}),gate(){return Promise.resolve(this.begin())},
isCurrent:()=>true,apply(){},fail(){}}});
</script></body></html>'''


def _room_html(chat_id=1, project_chats=()):
    """The one render of HTML: Main (chat 1, no Project rooms) unless a test names its own room."""
    return HTML.replace('ROOM_CHAT', str(chat_id)).replace('PROJECT_CHATS', json.dumps(list(project_chats)))


@pytest.mark.ui_browser
@pytest.mark.parametrize('engine', ['chromium', 'webkit'])
def test_physical_episode_content_survives_continue(tmp_path, engine):
    _exercise_episode_history(tmp_path, engine, chat_id=1)


@pytest.mark.ui_browser
@pytest.mark.parametrize('engine', ['chromium', 'webkit'])
def test_project_episode_content_survives_history_trim(tmp_path, engine):
    _exercise_episode_history(tmp_path, engine, chat_id=7)


@pytest.mark.ui_browser
@pytest.mark.parametrize('engine', ['chromium', 'webkit'])
def test_project_quota_episode_survives_continue(tmp_path, engine, monkeypatch):
    from ouroboros import config
    from ouroboros.gateway.history import make_chat_history_endpoint
    from ouroboros.outcomes import normalize_outcome_axes, public_task_result
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.task_results import write_task_result
    from ouroboros.task_status import execution_owner_record
    from ouroboros.terminal_projection import _project_row, live_terminal_event
    from supervisor import message_bus
    from tests.test_chat_history_paging_browser import _append, _store_promoted_quota_refusal

    monkeypatch.setattr(config, 'DATA_DIR', tmp_path)
    monkeypatch.setattr(config, 'SETTINGS_PATH', tmp_path / 'settings.json')
    project = create_project(tmp_path, 'e2', name='Report totals')
    chat_id = project['chat_id']
    for tid in ('e2', 'e3'):
        bind_task_to_project(tmp_path, tid, project['id'], chat_id, origin={'absent': 'system'})
    lineage = {'chat_id': chat_id, 'project_id': project['id'], 'root_task_id': 'e2', 'delegation_role': 'root'}
    task = {**lineage, 'id': 'e2', 'type': 'task', 'source': 'promote_chat_to_task', '_attempt': 1,
            'title': 'Continue: check totals', 'text': 'Check totals'}
    write_task_result(tmp_path, 'e2', 'running', **lineage, title=task['title'], source=task['source'], task_attempt=1,
                      execution_owner=execution_owner_record(tmp_path, task, 'pooled'))
    quota = _store_promoted_quota_refusal(tmp_path, task)
    _append(tmp_path, 'chat', [_project_row('e2', quota, {}, {})])
    response = asyncio.run(make_chat_history_endpoint(tmp_path)(SimpleNamespace(query_params={'chat_id': str(chat_id)})))
    [quota_row] = [r for r in json.loads(response.body)['messages']
                   if r.get('task_id') == 'e2' and r.get('system_type') == 'task_summary']
    assert quota_row['continuation_offer'] == {'eligible': True, 'cause': 'subscription_window_exhausted', 'refusal': ''}
    # The task's settled ending, not a row held on "Finalizing…" (outcome_final False) by an open phase.
    assert quota_row.get('outcome_final') is True and 'task_phase' not in quota_row, quota_row
    # Its live ending is no chat frame (the summary row is stored quietly; a history row has no chat_id of its own and
    # as a chat frame reads as Main's) but task_done on the bus, through the producer's own seam
    # (events_task_done._push_terminal_log: live_terminal_event -> LocalChatBridge.push_log, broadcast captured here).
    # The body is the producer's task_done_event type, address and outcome fields, in its forms, from the stored
    # record; the rest of _handle_task_done (cost, file recovery, queue, notices) is not under test.
    monkeypatch.setattr(message_bus, 'DATA_DIR', tmp_path)
    bridge, frames = message_bus.LocalChatBridge(), []
    bridge._broadcast_fn = frames.append
    done = {'ts': T, 'type': 'task_done', 'task_id': 'e2', 'task_type': 'task', 'chat_id': quota['chat_id'],
            **{key: str(quota[key]) for key in ('root_task_id', 'parent_task_id') if quota.get(key)},
            'status': quota['status'], 'execution_owner': quota.get('execution_owner') or {},
            'root_phase_checkpoint': quota.get('root_phase_checkpoint') or {},
            'outcome_axes': normalize_outcome_axes(quota), 'reason_code': quota.get('reason_code'),
            **{key: quota[key] for key in ('cancel_origin', 'finalization_recovery', 'review_status', 'model_execution')
               if isinstance(quota.get(key), dict)},
            **({'terminal_origin': str(quota['terminal_origin'])} if quota.get('terminal_origin') else {})}
    bridge.push_log(live_terminal_event(tmp_path, done, quota))
    [ending] = frames
    assert ending['type'] == 'log' and ending['chat_id'] == chat_id and ending.get('project_thread') is True, ending
    _exercise_episode_history(tmp_path, engine, chat_id, quota_case=(public_task_result(quota), quota_row, ending))


def _exercise_episode_history(tmp_path, engine, chat_id, *, quota_case=None):
    from playwright.sync_api import expect, sync_playwright

    room_html = _room_html(chat_id, [chat_id] if chat_id != 1 else ())

    review_bytes = b'Original physical review source\nREVIEW_SOURCE_TAIL\n'
    review_ref = {'kind': 'task_source', 'root': 'artifact_store',
                  'path': 'source_handles/context_checkpoints/old-review.txt',
                  'sha256': hashlib.sha256(review_bytes).hexdigest(), 'size': len(review_bytes)}
    details = {
        'e1': {'task_id': 'e1', 'status': 'failed', 'reason_code': 'provider_unavailable',
               'title': 'Original report', 'wake_summary': 'Checked the first half.', 'started_at': T, 'ts': T,
               'continuation_offer': {'eligible': True, 'cause': 'provider_unavailable', 'refusal': ''},
               'review_projection': {'panels': [{'panel_id': 'old-review', 'surface': 'task_acceptance',
                   'aggregate_signal': 'FAIL', 'reason': 'Preserved independent review detail', 'actors': [],
                   'applied_source_status': 'available', 'applied_source_ref': review_ref}]},
               'artifacts': [{'name': 'earlier.txt', 'size': 16, 'status': 'ready'}]},
        'e2': {'task_id': 'e2', 'status': 'running', 'title': 'Continue: check totals', 'started_at': T, 'ts': T,
               'continue_requester': 'owner', 'initiator': 'consciousness'},
        'e3': {'task_id': 'e3', 'status': 'running', 'title': 'Continue: publish totals', 'started_at': T, 'ts': T,
               'continue_requester': 'unknown', 'initiator': 'consciousness'},
    }
    history = []
    reads, posts = [], []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            path = urlsplit(self.path).path
            reads.append(path)
            content_type = 'application/json'
            status = 200
            if path == '/':
                data, content_type = room_html.encode(), 'text/html'
            elif path.startswith('/web/'):
                source = (ROOT / path.lstrip('/')).resolve()
                if source.is_relative_to(ROOT / 'web') and source.is_file():
                    data = source.read_bytes()
                    content_type = mimetypes.guess_type(source.name)[0] or 'text/plain'
                else:
                    data, status = b'not found', 404
            elif path == '/api/tasks/e1/artifacts/old-review.txt':
                data, content_type = review_bytes, 'text/plain'
            elif '/artifacts/' in path:
                data, content_type = b'earlier evidence\n', 'text/plain'
            elif path.startswith('/api/tasks/'):
                data = json.dumps(details.get(path.split('/')[3], {})).encode()
            elif path == '/api/chat/history':
                data = json.dumps({'messages': history, 'window': {'complete': True},
                                   'page_cursor': 'recent', 'has_more': False, 'next_cursor': None}).encode()
            else:
                data = json.dumps({'active_direct_turns': [], 'supervisor_ready': True}).encode()
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            if self.command != 'HEAD':
                self.wfile.write(data)

        def do_POST(self):
            posts.append(self.path)
            self.send_response(500)
            self.end_headers()

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    evidence = Path(os.environ.get('OUROBOROS_UI_EVIDENCE_DIR', tmp_path)) / engine
    if chat_id != 1 and quota_case is None:
        evidence /= 'project'
    evidence.mkdir(parents=True, exist_ok=True)
    facts = {}
    try:
        with sync_playwright() as playwright:
            browser = getattr(playwright, engine).launch()
            try:
                page = browser.new_page(viewport={'width': 1100, 'height': 850})
                errors = PageErrors(page, engine)
                page.goto(f'http://127.0.0.1:{server.server_port}/')
                page.wait_for_function('window.fixture?.instance.hasPaintedHistory()')

                def emit(kind, row):
                    page.evaluate('([kind,row])=>fixture.handlers.get(kind)(row)', [kind, row])

                def narrate(task_id, name, text):
                    row = {'chat_id': chat_id, 'task_id': task_id, 'role': 'assistant', 'is_progress': True,
                           'narration': True, 'text': text, 'suggested_name': name, 'ts': T,
                           **{k: details[task_id][k] for k in ('continue_requester', 'initiator') if k in details[task_id]}}
                    emit('chat', row)
                    emit('task_named', {'task_id': task_id, 'suggested_name': name})
                    return row

                def expand(card):
                    if card.get_attribute('data-expanded') != '1':
                        card.locator(':scope > [data-live-summary-button] [data-live-toggle]').click()

                def set_continuation(task_id, successor, state):
                    link = {'state': state, 'successor_task_id': successor}
                    details[task_id].update(continued_by=link, continuation_offer={
                        **link, 'eligible': False,
                        **({'refusal': 'continuation_unconfirmed', 'action_nonce': 'fixture-nonce'}
                           if state == 'bound' else {'refusal': 'already_continued'}),
                    })

                def report_successor(task_id):
                    page.evaluate('task => fixture.instance.hydrateStateSnapshot({supervisor_ready:true,'
                                  'active_chat_activities_complete:true,active_chat_activities:[task]})',
                                  {'task_id': task_id, 'activity_id': task_id, 'chat_id': chat_id,
                                   'kind': 'managed_task', 'phase': 'working', 'carrier': 'worker', 'started_at': 1792224000})

                if quota_case is not None:
                    quota_detail, quota_row, ending = quota_case
                    second_row = narrate('e2', 'Continue: check totals', 'Checking new totals')
                    second = page.locator('.chat-live-card[data-task-id="e2"]')
                    expand(second)
                    details['e2'].update(quota_detail, continuation_offer=quota_row['continuation_offer'])
                    emit('log', ending)  # the bus frame the producer broadcast for this ending
                    phase = second.locator(':scope > [data-live-summary-button] [data-live-phase]')
                    expect(phase).to_contain_text('Stopped')
                    expect(second.locator('[data-continue-task]')).to_have_text('Continue')
                    set_continuation('e2', 'e3', 'admitted')
                    third_row = narrate('e3', 'Continue: publish totals', 'Publishing totals')
                    report_successor('e3')
                    third = page.locator('.chat-live-card[data-task-id="e3"]')

                    def capture_quota_episode(name):
                        previous = third.locator('details[data-episode-task="e2"]')
                        expand(third)
                        heading = previous.locator(':scope > summary')
                        expect(heading).to_be_visible()
                        expect(heading).to_contain_text('Stopped')
                        expect(heading).to_contain_text('Model subscription quota ran out before the task could finish.')
                        expect(third.locator(':scope > [data-live-summary-button] [data-live-phase]')).to_have_text('Working')
                        if previous.get_attribute('open') is None:
                            heading.click()
                        expect(previous).to_have_attribute('open', '')
                        expect(previous.locator('[data-continue-task], [data-cancel-run]')).to_have_count(0)
                        previous.screenshot(path=evidence / name, animations='disabled')

                    capture_quota_episode('past-quota.png')
                    history[:] = [dict(third_row, history_id='h3'), dict(second_row, history_id='h2'),
                                  {**quota_row, 'continuation_offer': details['e2']['continuation_offer'],
                                   'ts': T, 'history_id': 'hs2'}]
                    page.reload()
                    page.wait_for_function('window.fixture?.instance.hasPaintedHistory()')
                    capture_quota_episode('past-quota-reloaded.png')
                    assert not errors.unexpected(), errors
                    assert not posts, posts
                    return

                first_row = narrate('e1', 'Original report', 'Checking original report')
                review_row = {'chat_id': chat_id, 'task_id': 'e1', 'role': 'system',
                              'system_type': 'acceptance_late_settlement', 'card_row': 'reviews',
                              'card_row_id': 'review:e1', 'text': 'Earlier independent criticism', 'ts': T}
                emit('chat', review_row)
                first = page.locator('.chat-live-card[data-task-id="e1"]')
                expand(first)
                first.locator('[data-result-files]').wait_for()
                page.evaluate('window.originalReviewDoor=document.querySelector(".chat-live-card[data-task-id=e1] [data-live-review-summary]")')
                page.screenshot(path=str(evidence / 'before.png'))
                # A Continue made elsewhere is learned from the predecessor's refreshed detail,
                # prompted by the new root in the census, not a new terminal frame for the old task.
                expect(first.locator('[data-continue-task]')).to_have_text('Continue')
                set_continuation('e1', 'e2', 'bound')
                second_row = narrate('e2', 'Continue: check totals', 'Checking new totals')
                second = page.locator('.chat-live-card[data-task-id="e2"]')
                report_successor('e2')
                expect(first.locator('[data-continue-task]')).to_have_text('Retry Continue')
                assert first.is_visible() and second.locator('details[data-episode-task="e1"]').count() == 0
                set_continuation('e1', 'e2', 'admitted')
                report_successor('e2')
                second.locator('details[data-episode-task="e1"]').wait_for(state='attached')
                expand(second)
                second.scroll_into_view_if_needed()
                page.screenshot(path=str(evidence / 'names.png'))
                own_facts = second.locator(':scope > .chat-live-details [data-live-facts]')
                own_facts.wait_for(state='visible')
                assert own_facts.locator('dt', has_text='Continued by').count() == 1
                assert own_facts.locator('dd', has_text='You').count() == 1
                assert own_facts.locator('dd', has_text='Consciousness').count() == 1
                page.screenshot(path=str(evidence / 'continued-by-you.png'))
                disclosure = second.locator('details[data-episode-task="e1"]')
                disclosure.locator(':scope > summary').click()
                disclosure.locator('[data-result-files]').wait_for(state='visible')
                disclosure.locator('[data-live-review-summary]').click()
                disclosure.locator('[data-review-group-toggle]').click()
                disclosure.locator('[data-review-facts] > summary').click()
                assert page.evaluate('window.originalReviewDoor===document.querySelector("details[data-episode-task=e1] [data-live-review-summary]")')
                read = disclosure.locator('[data-review-read-url]')
                source_url = read.get_attribute('data-review-read-url')
                assert source_url.startswith('/api/tasks/e1/artifacts/old-review.txt?source=')
                assert page.request.get(f'http://127.0.0.1:{server.server_port}' + source_url).body() == review_bytes
                read.click()
                reader = page.locator('dialog[open]:has(.document-reader-panel)')
                reader.locator('.document-reader-body', has_text='REVIEW_SOURCE_TAIL').wait_for()
                with page.expect_download() as review_download:
                    reader.locator('[data-reader-action="download"]').click()
                review_target = evidence / 'old-review.txt'
                review_download.value.save_as(review_target)
                assert review_target.read_bytes() == review_bytes
                page.keyboard.press('Escape')
                assert disclosure.locator('[data-review-attempt-detail]').get_by_text('Preserved independent review detail', exact=True).is_visible()
                assert 'Earlier independent criticism' in disclosure.inner_text()
                assert 'Continue: check totals' in second.locator('[data-live-episodes]').inner_text()
                assert second.locator('[data-live-episodes] [data-episode="1"] .chat-live-episode-summary').inner_text() == 'Checked the first half.'
                assert 'Checked the first half.' in disclosure.locator(':scope > summary').inner_text()
                assert second.locator(':scope > [data-live-summary-button] [data-live-title]').inner_text() == 'Original report'
                assert first.is_hidden()
                assert page.locator('.chat-live-card:visible').count() == 1
                # The original physical timeline remains functional, not a DOM screenshot.
                link = disclosure.locator('a').filter(has_text='earlier.txt')
                assert '/e1/' in link.get_attribute('href')
                with page.expect_download() as download:
                    link.click()
                target = evidence / 'downloaded-earlier.txt'
                download.value.save_as(target)
                assert target.read_bytes() == b'earlier evidence\n'
                # Late predecessor rows update the SAME disclosed nodes, not the current episode.
                details['e1']['artifacts'].append({'name': 'late.txt', 'size': 16, 'status': 'ready'})
                emit('chat', {**review_row, 'card_row_id': 'review:e1:late', 'text': 'Late predecessor criticism'})
                assert 'Late predecessor criticism' in disclosure.inner_text()
                assert page.evaluate('window.originalReviewDoor===document.querySelector("details[data-episode-task=e1] [data-live-review-summary]")')
                assert disclosure.locator('[data-review-read-url]').get_attribute('data-review-read-url') == source_url
                late_link = disclosure.locator('a').filter(has_text='late.txt')
                late_link.wait_for(state='visible')
                assert '/e1/' in late_link.get_attribute('href')
                with page.expect_download() as late_download:
                    late_link.click()
                late_target = evidence / 'downloaded-late.txt'
                late_download.value.save_as(late_target)
                assert late_target.read_bytes() == b'earlier evidence\n'
                assert second.locator(':scope > [data-live-summary-button] [data-live-title]').inner_text() == 'Original report'
                assert second.locator(':scope > [data-live-summary-button] [data-live-phase]').inner_text() == 'Working'
                assert not disclosure.locator('[data-continue-task], [data-cancel-run]').count()
                report_successor('e2')
                assert second.get_by_role('button', name='Stop…', exact=True).count() == 1
                page.screenshot(path=str(evidence / 'after.png'))
                facts['live'] = {'one_visible_card': page.locator('.chat-live-card:visible').count(),
                                 'earlier_text': disclosure.inner_text(), 'current_text': second.inner_text()}
                # A third Continue rehomes disclosures without nesting or copying their contents.
                details['e2'].update(status='failed', reason_code='provider_unavailable',
                                     continuation_offer={'eligible': True, 'cause': 'provider_unavailable', 'refusal': ''})
                emit('chat', {'chat_id': chat_id, 'task_id': 'e2', 'role': 'system', 'system_type': 'task_summary',
                              'status': 'failed', 'reason_code': 'provider_unavailable', 'ts': T})
                expect(second.locator('[data-continue-task]')).to_have_text('Continue')
                set_continuation('e2', 'e3', 'admitted')
                third_row = narrate('e3', 'Continue: publish totals', 'Publishing totals')
                report_successor('e3')
                third = page.locator('.chat-live-card[data-task-id="e3"]')
                third.locator('details[data-episode-task="e1"]').wait_for(state='attached')
                expand(third)
                own_facts = third.locator(':scope > .chat-live-details [data-live-facts]')
                own_facts.wait_for(state='visible')
                assert own_facts.locator('dt', has_text='Continued by').count() == 1
                assert own_facts.locator('dd', has_text='Not recorded').count() == 1
                assert third.locator('details[data-episode-task]').count() == 2
                assert third.locator('details[data-episode-task="e1"]').get_attribute('open') is not None
                assert page.evaluate('window.originalReviewDoor===document.querySelector("details[data-episode-task=e1] [data-live-review-summary]")')
                assert third.locator('details[data-episode-task="e1"] [data-review-read-url]').get_attribute('data-review-read-url') == source_url
                assert third.locator('[data-result-files]').count() == 1
                assert page.locator('.chat-live-card:visible').count() == 1
                # Rebuild from history in reverse physical arrival order, not the live objects.
                history[:] = [dict(third_row, history_id='h3'), dict(second_row, history_id='h2'),
                              dict(first_row, history_id='h1'), dict(review_row, history_id='hr'),
                              *({**first_row, 'text': f'Earlier step {n}', 'history_id': f'he{n}'} for n in range(40)),
                              {'chat_id': chat_id, 'task_id': 'e2', 'role': 'system', 'system_type': 'task_summary',
                               'status': 'failed', 'continuation_offer': details['e2']['continuation_offer'], 'ts': T, 'history_id': 'hs2'},
                              {'chat_id': chat_id, 'task_id': 'e1', 'role': 'system', 'system_type': 'task_summary',
                               'status': 'failed', 'continuation_offer': details['e1']['continuation_offer'], 'ts': T, 'history_id': 'hs1'}]
                page.reload()
                page.wait_for_function('window.fixture?.instance.hasPaintedHistory()')
                third = page.locator('.chat-live-card[data-task-id="e3"]')
                expand(third)
                assert third.locator('details[data-episode-task]').evaluate_all(
                    '(nodes)=>nodes.map(node=>node.dataset.episodeTask)') == ['e1', 'e2'], 'newer-link-first backfill keeps episode order'
                third.scroll_into_view_if_needed()
                page.screenshot(path=str(evidence / 'continued-by-unrecorded.png'))
                old = third.locator('details[data-episode-task="e1"]')
                old.locator(':scope > summary').click()
                old.locator('[data-result-files]').wait_for(state='visible')
                assert 'Earlier independent criticism' in old.inner_text()
                assert 'Continue: check totals' in third.locator('[data-live-episodes]').inner_text()
                assert page.locator('.chat-live-card:visible').count() == 1
                # A newest-page refresh evicts the old physical rows. Their content controller is
                # still owned by the mounted successor; re-adding the page must use it, not a dead copy.
                page.evaluate('''() => {
                    const old = document.querySelector('details[data-episode-task=e1]');
                    window.oldTimeline = old.querySelector('[data-live-timeline]');
                    window.originalReviewDoor = old.querySelector('[data-live-review-summary]');
                }''')
                file_link = old.locator('a[download="earlier.txt"]')
                file_url = file_link.get_attribute('href')
                full_history = history[:]
                newer_row = {'chat_id': chat_id, 'role': 'user', 'text': '\n'.join(f'Newer message line {n}' for n in range(60)),
                             'ts': '2026-10-17T09:00:00Z', 'history_id': 'newer'}
                history[:] = [dict(third_row, history_id='h3'), newer_row]
                old.locator(':scope > summary').click()
                page.locator('#chat-input').focus()
                page.evaluate('fixture.instance.showLatest()')
                page.evaluate('new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))')
                page.evaluate('fixture.instance.refreshHistory({revision:1})')
                assert old.locator('[data-result-files]').count() == 1
                assert 'Earlier independent criticism' not in old.text_content(), 'the prior page really was evicted'
                assert page.evaluate('window.oldTimeline===document.querySelector("details[data-episode-task=e1] [data-live-timeline]")')
                assert page.evaluate('window.originalReviewDoor===document.querySelector("details[data-episode-task=e1] [data-live-review-summary]")')
                assert file_link.get_attribute('href') == file_url and '/e1/' in file_url
                assert third.locator('details[data-episode-task]').evaluate_all('(nodes)=>nodes.map(node=>node.dataset.episodeTask)') == ['e1']
                assert third.locator('[data-live-episodes] [data-episode]').evaluate_all(
                    '(nodes)=>nodes.map(node=>node.dataset.episode)') == ['1', '3'], 'the empty second episode left, but the known chain did not renumber'
                old.locator(':scope > summary').click()
                file_link.wait_for(state='visible')
                old.locator('[data-live-review-summary]').click()
                old.locator('[data-review-group-toggle]').wait_for(state='visible')
                old.screenshot(path=evidence / 'earlier-page-released.png', animations='disabled')
                history[:] = full_history
                page.evaluate('fixture.instance.refreshHistory({revision:2})')
                assert 'Earlier independent criticism' in old.inner_text()
                facts['eviction_and_readd'] = True
                old.locator('[data-review-group-toggle]').click()
                old.locator('[data-review-facts] > summary').click()
                assert old.locator('[data-review-attempt-detail]').get_by_text('Preserved independent review detail', exact=True).is_visible()
                assert old.locator('[data-review-read-url]').get_attribute('data-review-read-url') == source_url
                # A long earlier episode keeps the expanded card's bounded timeline box and the one focus ring.
                box = old.locator(':scope > [data-live-timeline]').evaluate(
                    '(n)=>[getComputedStyle(n).maxHeight,getComputedStyle(n).overflowY,n.clientHeight,n.scrollHeight]')
                assert box[:2] == ['420px', 'auto'] and box[2] <= 420 < box[3], box
                page.keyboard.press('Shift')  # keyboard modality: script focus then counts as keyboard focus
                old.locator(':scope > summary').focus()
                ring = old.locator(':scope > summary').evaluate('''(node) => {
                    const probe = document.createElement('span');
                    probe.style.color = 'var(--focus-accent-border)';
                    document.body.append(probe);
                    const token = getComputedStyle(probe).color;
                    probe.remove();
                    const style = getComputedStyle(node);
                    return {visible: node.matches(':focus-visible'), token,
                            outline: [style.outlineStyle, style.outlineWidth, style.outlineOffset, style.outlineColor]};
                }''')
                if engine == 'chromium':  # WebKit's :focus-visible after a programmatic focus is engine-specific
                    assert ring['visible'] and ring['outline'] == ['solid', '2px', '2px', ring['token']], ring
                page.screenshot(path=str(evidence / 'history-box-focus.png'))
                facts.update(history_box=box, focus_ring=ring)
                page.set_viewport_size({'width': 390, 'height': 850})
                page.screenshot(path=str(evidence / 'reload-narrow.png'))
                facts['reload'] = third.inner_text()
                # Loaded details belong to this work's mounted card, not a second history cache. Now the whole
                # settled work leaves the page, so neither the original controller nor any shell can stay mounted.
                details['e3']['status'] = 'completed'
                emit('chat', {'chat_id': chat_id, 'task_id': 'e3', 'role': 'system', 'system_type': 'task_summary',
                              'status': 'completed', 'ts': T})
                expect(third.locator(':scope > [data-live-summary-button] [data-live-phase]')).to_have_text('Done')
                old.locator(':scope > summary').click()
                # Mount the later page first, so the last card is outside the actual reading viewport before eviction.
                tail = [{**newer_row, 'text': f'Later saved message {n}', 'history_id': f'tail-{n}'} for n in range(30)]
                history[:] = [*full_history, *tail]
                page.evaluate('fixture.instance.refreshHistory({revision:3})')
                page.locator('#chat-input').focus()
                page.evaluate('fixture.instance.showLatest()')
                page.wait_for_function('''() => document.querySelector('.chat-live-card[data-task-id=e3]').getBoundingClientRect().bottom
                    < document.getElementById('chat-messages').getBoundingClientRect().top''')
                history[:] = tail
                page.evaluate('fixture.instance.refreshHistory({revision:4})')
                assert page.locator('.chat-live-card, details[data-episode-task]').count() == 0
                assert page.evaluate('!window.oldTimeline.isConnected && !window.originalReviewDoor.isConnected')
                page.evaluate('fixture.instance.destroy(); fixture.instance.destroy()')
                assert page.evaluate('fixture.handlers.size') == 0
                assert page.locator('.chat-live-card').count() == 0
                assert not errors.unexpected(), errors
                assert not posts, posts
                facts.update(errors=errors, posts=posts, sent=page.evaluate('fixture.sent'), destroyed=True)
            finally:
                browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)
        if quota_case is None:
            (evidence / 'facts.json').write_text(json.dumps(facts, indent=2), encoding='utf-8')


@pytest.mark.ui_browser
@pytest.mark.parametrize('engine', ['chromium', 'webkit'])
def test_an_adoption_announced_before_its_card_mounts_keeps_the_head(engine):
    """#4054: the early-name buffer through the real chat: the author's adoption, then a plain announcement, then the
    card and its final without a title; the same order without an adoption shows the whole line in the name's place."""
    from playwright.sync_api import expect, sync_playwright

    def serve(route):
        path = urlsplit(route.request.url).path
        source = (ROOT / path.lstrip('/')).resolve()
        if path == '/':
            route.fulfill(body=_room_html(), content_type='text/html')
        elif source.is_relative_to(ROOT / 'web') and source.is_file():
            route.fulfill(body=source.read_bytes(), content_type=mimetypes.guess_type(source.name)[0] or 'text/plain')
        elif path == '/api/chat/history':
            route.fulfill(json={'messages': [], 'window': {'complete': True}, 'page_cursor': 'recent',
                                'has_more': False, 'next_cursor': None})
        else:
            route.fulfill(json={'active_direct_turns': [], 'supervisor_ready': True})

    line = 'Ready! also checked the tables.'
    with sync_playwright() as playwright:
        browser = getattr(playwright, engine).launch()
        try:
            page = browser.new_page(viewport={'width': 1100, 'height': 850})
            page.route('**/*', serve)
            page.goto('http://127.0.0.1/')
            page.wait_for_function('window.fixture?.instance.hasPaintedHistory()')

            def emit(kind, row):
                page.evaluate('([kind,row])=>fixture.handlers.get(kind)(row)', [kind, row])

            emit('task_named', {'task_id': 'adopted', 'suggested_name': 'Ready!', 'title': 'Ready!'})
            for task_id, head in (('adopted', 'Ready!'), ('plain', line)):
                older = 'Earlier name' if task_id == 'adopted' else 'Ready!'
                emit('task_named', {'task_id': task_id, 'suggested_name': older})
                emit('chat', {'chat_id': 1, 'task_id': task_id, 'role': 'assistant', 'is_progress': True, 'narration': True,
                              'text': 'Checking', 'content': 'Checking', 'ts': T})
                emit('log', {'chat_id': 1, 'data': {'type': 'task_done', 'task_id': task_id, 'status': 'completed', 'ts': T,
                                                    'suggested_name': older, 'wake_summary': 'Ready!', 'wake_line': line}})
                title = page.locator(f'.chat-live-card[data-task-id="{task_id}"] [data-live-title]')
                expect(title).to_have_text(head)
        finally:
            browser.close()
