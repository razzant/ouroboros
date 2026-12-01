"""Independent acceptance instrument: actual default history, actual SPA and one delayed fetch."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import os
from pathlib import Path

import pytest

from ouroboros import dialogue_store
from supervisor import message_bus
from types import SimpleNamespace
from tests._store_shared import seed_result
from tests.test_ui_smoke_playwright import direct_server_with_data, settle_first_launch

ROOT, PARENT, IDS = 'qa-root-4549', 'qa-middle-4549', ('qa-reader-one', 'qa-reader-two')
DIGEST = 'Digest from the root: two observations reviewed.'
REPORTS = {tid: f'Reader {idx} full report begins.\n\n' + '\n\n'.join(
    f'Observation {line:02}: the named panel and sequence were preserved in this synthetic example.' for line in range(54)
) + f'\n\nReader {idx} exact end marker.' for idx, tid in enumerate(IDS, 1)}
BASE = datetime(2026, 6, 1, tzinfo=timezone.utc)


def ts(seconds):
    return (BASE + timedelta(seconds=seconds)).isoformat()


def seed_tree(root, api, monkeypatch):
    # Invoke the production persistence/classification seam. Only the transport
    # is a stub: no actual message leaves this task-owned synthetic database.
    monkeypatch.setattr(message_bus, 'DATA_DIR', root)
    monkeypatch.setattr(message_bus, 'load_state', lambda: {'owner_id': 1})
    monkeypatch.setattr(message_bus, 'get_bridge', lambda: SimpleNamespace(send_message=lambda *a, **k: (True, 'fixture')))

    def deliver(tid, text, when, meta):
        delivery = f'final:{tid}:{sha256(text.encode()).hexdigest()}'
        message_bus.send_with_budget(1, text, fmt='markdown', task_id=tid, ts=ts(when),
                                     progress_meta={**meta, 'delivery_id': delivery}, require_write=True, local_only=True)

    card = lambda tid: {"delegation_role": "subagent", "parent_task_id": PARENT, "root_task_id": ROOT,
                        "subagent_task_id": tid, "role_label": "Reader"}
    seed_result(root, ROOT, {"task_id": ROOT, "status": "completed", "chat_id": 1,
                            "delegation_role": "root", "root_task_id": ROOT, "result": DIGEST})
    seed_result(root, PARENT, {"task_id": PARENT, "status": "cancelled", "chat_id": 1, "delegation_role": "subagent",
                              "parent_task_id": ROOT, "root_task_id": ROOT})
    for tid, text in REPORTS.items():
        seed_result(root, tid, {"task_id": tid, "status": "completed", "chat_id": 1, "result": text, **card(tid)})
    # Give the completed tree a real older page. A plain parent report from
    # before the user messages stays below the default 150 conversation rows.
    # Its own lifecycle would be anchored by the represented root even if old.
    dialogue_store.append(root, 'chat', {'chat_id': 1, 'direction': 'out', 'task_id': PARENT,
                          'ts': ts(6), 'text': 'Notes from the earlier parent.', 'delegation_role': 'subagent',
                          'parent_task_id': ROOT, 'root_task_id': ROOT, 'subagent_task_id': PARENT})
    for i in range(150):
        dialogue_store.append(root, 'chat', {'chat_id': 1, 'direction': 'in', 'ts': ts(20 + i/100),
                              'text': f'Synthetic prior user message {i + 1}.'})
    for seq, tid in enumerate(IDS):
        for j, event in enumerate(('scheduled', 'running', 'completed')):
            dialogue_store.append(root, "progress", {"ts": ts(10 + 3*seq + j), "chat_id": 1, "task_id": tid,
                                  "content": f'Old {tid} {event}', "subagent_event": event, **card(tid)})
    revision = [api('/api/state')['main_visible_revision']]
    for seq, (tid, text) in enumerate(REPORTS.items()):
        deliver(tid, text, 24 + seq, card(tid))
        revision.append(api('/api/state')['main_visible_revision'])
    deliver(ROOT, DIGEST, 26, {'delegation_role': 'root', 'root_task_id': ROOT})
    revision.append(api('/api/state')['main_visible_revision'])
    assert revision == [revision[0], revision[0], revision[0], revision[0] + 1], revision
    noise = 'qa-fresh-unrelated'
    seed_result(root, noise, {"task_id": noise, "status": "completed", "chat_id": 1, "delegation_role": "root"})
    for i in range(76):
        dialogue_store.append(root, 'progress', {"ts": ts(180 + i), "chat_id": 1, "task_id": noise,
                              "content": f'New unrelated update {i:03}'})
    return revision


HOLD = '''() => {
  const underlying = window.fetch.bind(window);
  window.__probeHeld = false;
  window.__probeRelease = null;
  window.fetch = async (input, init) => {
    const url = new URL(typeof input === 'string' ? input : input.url, location.href);
    if (url.pathname === '/api/chat/history' && Number(url.searchParams.get('chat_id') || 1) === 1 && !window.__probeHeld) {
      window.__probeHeld = true;
      await new Promise(done => { window.__probeRelease = done; });
    }
    return underlying(input, init);
  };
}'''


def feed_counts(page):
    rows = page.locator('#chat-messages .chat-bubble').evaluate_all(
        "rows => rows.filter(n => !n.closest('.chat-live-card')).map(n => n.textContent)")
    return {"root": sum(DIGEST in row for row in rows), "reports": [
        sum(f'Reader {idx} full report begins.' in row for row in rows) for idx in (1, 2)]}


def open_page(page, url):
    page.goto(url, wait_until='domcontentloaded', timeout=30_000)
    page.locator('#chat-messages').wait_for(state='visible', timeout=30_000)


def painted(page, *, preview=False):
    bubble = page.locator('#chat-messages .chat-saved-preview .chat-bubble' if preview else
                          '#chat-messages .chat-bubble:not([data-preview-history-id])')
    bubble.get_by_text(DIGEST, exact=True).first.wait_for(state='visible', timeout=15_000)
    page.evaluate('() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))')


def read_full_report(page, tid, *, phase='done'):
    from playwright.sync_api import expect

    card = page.locator(f'#chat-messages .chat-live-card[data-task-id="{tid}"]')
    card.wait_for(state='visible', timeout=15_000)
    assert card.get_attribute('data-finished') == '1'
    assert card.locator('[data-live-phase]').get_attribute('data-phase') == phase
    disclosure = card.locator(':scope > [data-live-summary-button] [data-live-disclosure]')
    if disclosure.get_attribute('aria-expanded') != 'true':
        disclosure.click()
    expect(disclosure).to_have_attribute('aria-expanded', 'true')
    timeline = card.locator(':scope > [data-live-timeline]')
    timeline.wait_for(state='visible', timeout=10_000)
    report = REPORTS[tid]
    line = timeline.locator(':scope > .chat-live-line').filter(has_text=report.split('\n\n', 1)[0])
    expect(line).to_have_count(1)
    toggle = line.locator('[data-live-line-toggle]')
    if toggle.get_attribute('aria-expanded') != 'true':
        toggle.click()
    expect(line).to_have_attribute('data-expanded', '1')
    body = line.locator(':scope > .chat-live-line-body')
    body.wait_for(state='visible', timeout=10_000)
    node_text = 'el => el.lastChild?.nodeType === Node.TEXT_NODE ? el.lastChild.data : null'
    actual = body.evaluate(node_text)
    assert actual is not None and actual.strip() == report, (
        tid, len(report), len(actual or ''), (actual or '')[-100:],
    )
    tail = report.rsplit('\n\n', 1)[-1]
    reachable = body.evaluate('''(el, tail) => {
        const timeline = el.closest('[data-live-timeline]');
        timeline.scrollIntoView({block: 'center', behavior: 'instant'});
        const node = el.lastChild;
        const end = node.data.trimEnd().length;
        const range = document.createRange();
        range.setStart(node, end - tail.length);
        range.setEnd(node, end);
        const marker = range.getBoundingClientRect();
        const box = timeline.getBoundingClientRect();
        timeline.scrollTop += (marker.top + marker.bottom - box.top - box.bottom) / 2;
        const rects = [...range.getClientRects()];
        return rects.length > 0 && rects.every(r => r.width > 0 && r.height > 0 &&
            document.elementFromPoint((r.left + r.right) / 2, (r.top + r.bottom) / 2) === el);
    }''', tail)
    assert reachable, (tid, 'exact end marker is present but not visible after scrolling')


@pytest.mark.ui_browser
def test_issue_4549_actual_main(direct_server_with_data, tmp_path, monkeypatch):
    from playwright import sync_api
    from ouroboros.test_evidence import diagnostic_directory
    from ouroboros.tools.browser import _set_playwright_browsers_path_if_bundled
    _set_playwright_browsers_path_if_bundled()
    settle_first_launch(direct_server_with_data)
    url, root = direct_server_with_data['url'], direct_server_with_data['data_dir']
    evidence = diagnostic_directory(Path(os.environ.get('EVIDENCE_4549') or tmp_path / 'frames'),
                                    'main-4549-consumer', publish=True)
    engine = os.environ.get('OUROBOROS_UI_BROWSER_ENGINE') or os.environ.get('ENGINE_4549', 'chromium')
    expected_exposure = os.environ.get('EXPECT_4549_BASELINE') == '1'
    with sync_api.sync_playwright() as pw:
        req = pw.request.new_context(base_url=url)
        def api(path):
            reply = req.get(path)
            assert reply.ok, (path, reply.status, reply.text()[:400])
            return reply.json()
        summary = {'revision': seed_tree(root, api, monkeypatch)}
        history = api('/api/chat/history?chat_id=1')
        rows = history['messages']
        assert not any(row.get('task_id') == PARENT for row in rows), 'Middle task must be outside default window'
        assert not any(row.get('is_progress') and row.get('task_id') in IDS for row in rows)
        summary['history'] = {tid: {"complete_text": any(r.get('text') == text for r in rows if r.get('task_id') == tid),
                                  "role": [r.get('delegation_role') for r in rows if r.get('task_id') == tid]}
                              for tid, text in REPORTS.items()}
        assert all(row['complete_text'] for row in summary['history'].values()), summary
        assert len([r for r in rows if r.get('text') == DIGEST]) == 1
        browser = getattr(pw, engine).launch(headless=True)
        try:
            context = browser.new_context(viewport={'width': 1280, 'height': 900})
            first = context.new_page()
            open_page(first, url)
            painted(first)
            summary['after_get'] = feed_counts(first)
            middle = f'#chat-messages .chat-live-card[data-task-id="{PARENT}"]'
            assert first.locator(middle).count() == 0
            first.screenshot(path=str(evidence / 'first-main.png'), animations='disabled')
            # The second page has the first page's saved preview at the same origin/profile.
            second = context.new_page()
            second.add_init_script(f'({HOLD})()')
            open_page(second, url)
            second.wait_for_function('() => window.__probeHeld && typeof window.__probeRelease === "function"')
            painted(second, preview=True)
            assert second.locator('#chat-messages .chat-saved-preview').count() == 1
            summary['before_get_second'] = feed_counts(second)
            (evidence / 'observations.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
            second.screenshot(path=str(evidence / 'same-profile-before-get.png'), animations='disabled')
            with second.expect_response(lambda r: '/api/chat/history?' in r.url and r.ok):
                second.evaluate('() => window.__probeRelease()')
            painted(second)
            second.locator('#chat-messages .chat-saved-preview').wait_for(state='detached')
            summary['after_get_second'] = feed_counts(second)
            if not expected_exposure:
                summary['complete_reports_in_both_windows'] = []
                for idx, tid in enumerate(IDS, 1):
                    read_full_report(first, tid)
                    first.screenshot(path=str(evidence / f'expanded-reader-{idx}.png'), animations='disabled')
                    read_full_report(second, tid)
                    summary['complete_reports_in_both_windows'].append(tid)
                assert second.locator(middle).count() == 0
                assert summary['after_get_second'] == {'root': 1, 'reports': [0, 0]}
                (evidence / 'observations.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
                # Exercise the real older cursor, not a fabricated API answer.
                assert history.get('next_cursor') and history.get('has_more')
                older = second.locator('#chat-messages .chat-load-older-btn')
                with second.expect_response(lambda r: '/api/chat/history?' in r.url and 'cursor=' in r.url and r.ok) as response:
                    older.click(timeout=15_000)
                older_rows = response.value.json()['messages']
                assert any(row.get('task_id') == PARENT and row.get('task_terminal_status') == 'cancelled'
                           for row in older_rows)
                # The older response can mount the finished middle under the
                # finished root. Reveal it via the same Details control a reader uses.
                root_card = second.locator(f'#chat-messages .chat-live-card[data-task-id="{ROOT}"]')
                parent = root_card.locator(f':scope > [data-subagents-for="{ROOT}"] > .chat-live-card[data-task-id="{PARENT}"]')
                parent.wait_for(state='attached', timeout=15_000)
                assert root_card.count() == parent.count() == 1
                assert root_card.get_attribute('data-finished') == '1'
                root_toggle = root_card.locator(':scope > [data-live-summary-button] [data-live-disclosure]')
                if root_toggle.get_attribute('aria-expanded') != 'true':
                    root_toggle.click()
                parent.wait_for(state='visible', timeout=15_000)
                assert root_toggle.get_attribute('aria-expanded') == 'true'
                assert parent.get_attribute('data-finished') == '1'
                disclosure = parent.locator(':scope > [data-live-summary-button] [data-live-disclosure]')
                if disclosure.get_attribute('aria-expanded') != 'true':
                    disclosure.click()
                nested = parent.locator(f':scope > [data-subagents-for="{PARENT}"]')
                nested.wait_for(state='visible', timeout=15_000)
                for tid in IDS:
                    assert nested.locator(f'.chat-live-card[data-task-id="{tid}"]').count() == 1
                    read_full_report(second, tid)
                summary['older_parent_cancelled'] = True
                summary['after_older'] = feed_counts(second)
                assert summary['after_older'] == {'root': 1, 'reports': [0, 0]}
                nested.scroll_into_view_if_needed()
                second.screenshot(path=str(evidence / 'older-nested.png'), animations='disabled')
            (evidence / 'observations.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
            print(json.dumps(summary))
            expected_feed = {'root': 1, 'reports': [1, 1] if expected_exposure else [0, 0]}
            expected_role = [None if expected_exposure else 'subagent']
            assert all(row['role'] == expected_role for row in summary['history'].values()), summary
            assert summary['after_get'] == summary['before_get_second'] == expected_feed, summary
        finally:
            browser.close()
            req.dispose()
