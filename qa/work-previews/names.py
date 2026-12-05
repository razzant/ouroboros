"""Read a late, independently coined name and a cold title in the mounted chat."""
import json
import os
import subprocess as sp
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

sys.path.insert(0, str(Path.cwd()))
import pytest
from starlette.requests import Request
from ouroboros.gateway.tasks import _task_get_response
from ouroboros.gateway.ws import _encode
from ouroboros.task_results import write_task_result
from tests import test_continue_stable_name as naming, test_task_card_b_browser as cards

NAME = 'Ready!'
LINE = 'Ready! also checked the tables.'
GIST = LINE + ' Other facts.'
LATE, COLD = 'late-report', 'cold-report'
NARRATION = 'Checking the tables'


def read_detail(root, tid):
    response = _task_get_response(Request({'type': 'http', 'method': 'GET', 'path': '/api/tasks/' + tid,
       'headers': [], 'query_string': b'', 'path_params': {'task_id': tid},
       'app': SimpleNamespace(state=SimpleNamespace(drive_root=root))}))
    assert response.status_code == 200
    return json.loads(response.body)


def sources():
    with TemporaryDirectory(prefix='preview-names-') as temp, pytest.MonkeyPatch.context() as mp:
        root = Path(temp)
        env = naming.env.__wrapped__(root, mp)
        write_task_result(root, LATE, 'running', chat_id=1)
        def finish():
            write_task_result(root, LATE, 'completed', wake_summary=GIST)
        [event] = naming._late_namer(env, mp, LATE, finish, NAME)  # model transport alone is stubbed
        handle, emitted = naming._live(env)
        handle(event)
        [announced] = emitted
        assert announced == {'type': 'task_named', 'task_id': LATE, 'suggested_name': NAME, 'model_coined': True}
        late = read_detail(root, LATE)
        assert late['suggested_name'] == NAME and late['named_by_summary'] is False
        write_task_result(root, COLD, 'completed', title=NAME, suggested_name=None, wake_summary=GIST, chat_id=7)
        cold = read_detail(root, COLD)
        assert cold['title'] == NAME and not cold.get('suggested_name')
        for d in (cold, late):
            assert (d['wake_summary'], d['wake_line']) == (NAME, LINE)
        return announced, late, cold


def walk(out, expected_tree, engine):
    assert not os.getenv('OUROBOROS_UI_BROWSER_EXECUTABLE')
    assert sp.check_output(['git', 'write-tree'], text=True).strip() == expected_tree
    out.mkdir(parents=True, exist_ok=False)
    announced, late, cold = sources()
    if engine == 'source-only':
        print('NAME_PRODUCER_OK', expected_tree)
        return
    from playwright.sync_api import expect, sync_playwright
    seen = {}
    def observed(room, tid, scene):
        card = room['page'].locator(f'#chat-messages > .chat-live-card[data-task-id="{tid}"]')
        head = card.locator('[data-live-title]').first
        line = card.locator('[data-live-activity]').first
        expect(head).to_have_text(NAME, timeout=8000)
        expect(line).to_be_visible(timeout=8000)
        expect(line).to_have_text(LINE, timeout=8000)
        seen[scene] = [head.inner_text(), line.inner_text()]
        card.screenshot(path=str(out / (scene + '.png')), animations='disabled')

    # Read history before the sync browser opens its own asyncio loop.
    from reopen_fixture import build
    with TemporaryDirectory(prefix='preview-history-') as temp, pytest.MonkeyPatch.context() as mp:
        real_page, frames = build(Path(temp), mp)

    with sync_playwright() as pw:
        # The initial page sees a real projected ending without any name. Deliver the writer's actual frame later.
        start = cards._say(LATE, NARRATION, cards._at('22:45'))
        raw = cards._done(LATE, cards._at('22:46'), wake_summary=GIST)
        channel, data = raw
        live_end = (channel, json.loads(_encode({'type':'log', **data})))
        assert live_end[1]['data']['wake_line'] == LINE
        with cards.card_room(pw, engine, 'light', 1050, 679) as room:
            room['emit']([start, live_end])
            card = room['page'].locator(f'#chat-messages > .chat-live-card[data-task-id="{LATE}"]')
            expect(card.locator('[data-live-phase]').first).to_have_text('Done', timeout=8000)
            expect(card.locator('[data-live-title]').first).not_to_have_text(NAME)
            room['emit']([('task_named', announced), ('task_named', announced)])
            observed(room, LATE, 'late-name-live')
            # Reopen using the actual history endpoint, with the late task's published and current names both present.
            # Hold all task detail reads: only the history response may supply this first paint.
            room['hold'].update(frames)
            page = room['page']
            page.route('**/api/chat/history*', lambda route: route.fulfill(content_type='application/json', body=json.dumps(real_page)))
            room['load']()
            for tid in ('same-name', 'different-name', 'unnamed'):
                observed(room, tid, 'reopened-' + tid)
        # No name frame or suggestion in this part. Hold the actual detail response until the cold card has painted.
        start = cards._say(COLD, NARRATION, cards._at('22:44'))
        history = cards._history([start, cards._done(COLD, cards._at('22:45'))])
        for r in history: r['chat_id'] = 7
        with cards.card_room(pw, engine, 'light', 1050, 679, chat_id=7, details={COLD:cold}) as room:
            room['hold'].add(COLD); room['rows'][:] = history; room['load']()
            page = room['page']; card = page.locator(f'#chat-messages > .chat-live-card[data-task-id="{COLD}"]')
            expect(card.locator('[data-live-title]').first).to_have_text(NARRATION, timeout=8000)
            for _ in range(100):
                if room['held']: break
                page.wait_for_timeout(50)
            assert room['held'], 'no detail read for the cold record'
            room['hold'].clear(); held, room['held'][:] = list(room['held']), []
            for route, data in held:
                assert route.request.url.endswith('/api/tasks/' + COLD)
                route.fulfill(content_type='application/json', body=json.dumps(data))
            observed(room, COLD, 'cold-title-after-detail')
    assert len(seen) == 5
    (out/'names.json').write_text(json.dumps({'tree':expected_tree,'engine':engine,'seen':seen}, indent=2) + '\n')
    print('NAME_BROWSER_OK', engine, expected_tree)


if __name__ == '__main__':
    dest, tree, engine = sys.argv[1:]
    assert engine in ('source-only','webkit','chromium')
    walk(Path(dest), tree, engine)
