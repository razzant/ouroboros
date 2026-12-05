"""The two outstanding comparisons and a cold card's first history/detail reads."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

sys.path.insert(0, str(Path.cwd()))
PRODUCT = '25bd094b560d712782170b72baa66edaae1eb7f5'
BASE = 'adf8b35875dd1acb74be14a591a6d447f65c9a5a'
TREE = '4ee2993f6c4bbc96fa6345f0d26e3f8ba017b72a'
TITLE, LINE = 'Ready!', 'Ready! also checked the tables.'
NARRATION, TID = 'Checking the tables', 'ordinary-report'


def check_product():
    for args, expected in [(['rev-parse', 'HEAD'], PRODUCT), (['write-tree'], TREE), (['rev-parse', 'HEAD^'], BASE)]:
        assert sp.check_output(['git', *args], text=True).strip() == expected
    sp.run(['git', 'diff', '--quiet'], check=True)


def measure(out):
    # This is a qualification-branch push, so the release-event pytest comparison legitimately skipped.
    # Apply the same measurers and blocking verdict to our explicitly named product/base instead.
    from tests import test_reference_book_budgets as books
    rows = []
    for key, measure in [(books.BODY_MAP_TEXT, lambda ref: books.body_map_bytes(books.REPO, ref)),
                         *((key, lambda ref, key=key: books.ruled_text_bytes(books.REPO, key, ref)) for key in books.RULED_TEXTS)]:
        before, after = measure(BASE), measure('')
        assert type(before) is int and type(after) is int, (key, before, after)
        ok, reason = books.book_growth_verdict(key, before, after, 'block')
        rows.append({'text': key, 'base_bytes': before, 'product_bytes': after, 'passed': ok, 'reason': reason})
    (out / 'sizes.json').write_text(json.dumps({'base': BASE, 'product': PRODUCT, 'texts': rows}, indent=2) + '\n')
    assert rows and all(r['passed'] for r in rows), rows
    print('PAIRWISE_TEXTS_OK', rows, flush=True)


def sources():
    from names import read_detail
    from ouroboros import dialogue_store
    from ouroboros.gateway.history import make_chat_history_endpoint
    from ouroboros.project_dialogue import append_terminal_task_projection
    from ouroboros.task_results import write_task_result
    from tests._dialogue import confirm_first_use
    with TemporaryDirectory(prefix='first-card-') as temp:
        root = Path(temp)
        confirm_first_use(root)
        task = {'id': TID, 'chat_id': 1, 'root_task_id': TID, 'delegation_role': 'root', 'task_attempt': 1,
                'title': TITLE, '_is_direct_chat': True}
        write_task_result(root, TID, 'running', **{k:v for k,v in task.items() if k != 'id'})
        dialogue_store.append(root, 'progress', {'task_id': TID, 'chat_id': 1, 'direction': 'out', 'text': NARRATION,
            'is_progress': True, 'narration': True, 'task_attempt': 1, 'ts': '2026-01-01T10:00:00Z'})
        result = write_task_result(root, TID, 'completed', wake_summary=LINE + ' Other facts.', result='Checked the tables.',
            suggested_name=None, terminal_origin='model_final', _terminal_observed=True)
        assert append_terminal_task_projection(root, TID, task, result, {'chat_id': 1, 'task_attempt': 1})
        detail = read_detail(root, TID)
        response = asyncio.run(make_chat_history_endpoint(root)(SimpleNamespace(query_params={'chat_id': '1'})))
        assert response.status_code == 200
        page = json.loads(response.body)
        assert (detail['title'], detail['wake_line']) == (TITLE, LINE) and not detail.get('suggested_name')
        return page, detail


def visit(out, engine):
    from playwright.sync_api import expect, sync_playwright
    from tests import test_task_card_b_browser as cards
    assert not os.environ.get('OUROBOROS_UI_BROWSER_EXECUTABLE')
    actual, detail = sources()
    facts = {'product': PRODUCT, 'tree': TREE, 'engine': engine, 'scenes': {}}
    def read(card, name):
        head = card.locator(':scope > [data-live-summary-button] [data-live-title]').first
        line = card.locator(':scope > [data-live-summary-button] [data-live-activity]').first
        expect(head).to_have_text(TITLE); expect(line).to_be_visible(); expect(line).to_have_text(LINE)
        assert head.is_visible() and card.get_attribute('data-portal') != '1'
        card.screenshot(path=str(out / (engine + '-' + name + '.png')), animations='disabled')
        facts['scenes'][name] = [head.inner_text(), line.inner_text()]
    with sync_playwright() as pw, cards.card_room(pw, engine, 'light', 1050, 679, details={TID: detail}) as room:
        page = room['page']; page.set_default_timeout(8000)
        room['hold'].add(TID)
        history_route = '**/api/chat/history*'
        page.route(history_route, lambda r: r.fulfill(content_type='application/json', body=json.dumps(actual)))
        room['load']()
        card = page.locator(f'#chat-messages > .chat-live-card[data-task-id="{TID}"]')
        read(card, 'first-history')  # the current history already carries this work's title; no name frame and no detail answer
        page.unroute(history_route)
        # Older history can lack the work's name. A clean completed card reads its record when Details is opened.
        room['rows'][:] = cards._history([cards._say(TID, NARRATION, cards._at('22:44')),
                                         cards._done(TID, cards._at('22:45'))])
        room['load']()
        head = card.locator(':scope > [data-live-summary-button] [data-live-title]').first
        expect(head).to_have_text(NARRATION)
        toggle = card.locator(':scope > [data-live-summary-button] [data-live-toggle]')
        with page.expect_request(lambda req: req.url.endswith('/api/tasks/' + TID)):
            toggle.click()
        for _ in range(100):
            if room['held']: break
            page.wait_for_timeout(50)
        assert room['held'], 'Details must request the work record'
        room['hold'].clear(); held, room['held'][:] = list(room['held']), []
        for route, data in held:
            assert route.request.url.endswith('/api/tasks/' + TID) and data == detail
            route.fulfill(content_type='application/json', body=json.dumps(data))
        expect(head).to_have_text(TITLE)
        expect(card).to_have_attribute('data-expanded', '1')
        toggle.click()
        read(card, 'after-first-details')
    (out / (engine + '.json')).write_text(json.dumps(facts, indent=2) + '\n')
    print('COLD_CARD_OK', json.dumps(facts), flush=True)


if __name__ == '__main__':
    which, dest = sys.argv[1:]; out = Path(dest); out.mkdir(parents=True, exist_ok=True)
    check_product()
    if which == 'texts': measure(out)
    else:
        assert which in ('chromium', 'webkit')
        visit(out, which)
