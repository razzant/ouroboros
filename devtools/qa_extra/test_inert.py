"""Offline browser witness for #2293; only the real web modules and synthetic host inputs."""
from contextlib import ExitStack
from datetime import datetime, timezone
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
from threading import Thread
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from playwright.sync_api import Error as BrowserError, sync_playwright

REPO = Path.cwd().resolve()
sys.path.insert(0, str(REPO))
from ouroboros import consciousness_view as view
from ouroboros.consciousness import BackgroundConsciousness
from ouroboros.store import StoreBusy
from ouroboros.usage_store import UsageLockUnavailable

ART = Path(__file__).resolve().parent
NOW = '2026-11-29T14:05:00Z'
STAMP = '2026-11-29T14:27:00Z'
OLD = 'Own time'
EXACT = 'Own time'
TITLE_RU = 'Собственное время'


def snapshots():
    # Run the actual description and coverage producers over synthetic selections and typed failures.
    clock = object.__new__(BackgroundConsciousness)
    clock._drive_root = ART / 'unused-synthetic-root'
    clock.status_snapshot = lambda: {'next_wake_at': STAMP, 'last_wake_outcome': 'failed',
                                     'last_error': 'E_DEMO "paper" & <literal>', 'places_brief': []}
    when = datetime.fromisoformat(NOW.replace('Z', '+00:00')).timestamp()
    wakes = [{'task_id':f'fixture-{i}','cause':'focus' if i >= 30 else 'own_clock', 'phase':'done',
              'place_label':'Example place' if i >= 30 else '', 'started_at':NOW, 'checks':[]} for i in range(50)]
    with ExitStack() as stack:
        stack.enter_context(patch.object(view, 'time', SimpleNamespace(time=lambda:when)))
        stack.enter_context(patch.object(view, '_DISPLAY_ZONE', timezone.utc))
        ids = stack.enter_context(patch.object(view, 'wake_ids'))
        read = stack.enter_context(patch.object(view, 'recent_wakes'))
        ids.return_value, read.return_value = [], []
        full = clock.details_snapshot(True)
        ids.return_value, read.return_value = [wake['task_id'] for wake in wakes], wakes
        mixed = clock.details_snapshot(True)
        read.return_value = [dict(wake, cause='own', place_label='') for wake in wakes]
        capped = clock.details_snapshot(True)
        ids.side_effect = UsageLockUnavailable('synthetic busy')
        busy = clock.details_snapshot(True)
        fault = StoreBusy('synthetic busy')
        fault.store_name = 'E_STORE_DEMO'
        ids.side_effect = fault
        unreadable = clock.details_snapshot(True)
        refused = view.describe_consciousness_state({'next_wake_at': STAMP, 'places_brief': [],
            'last_wake_outcome': 'rejected:E_DEMO_REFUSED'}, True)
        overdue = view.describe_consciousness_state({'next_wake_at': '2026-11-29T13:57:00Z','places_brief':[],
            'last_wake_outcome': 'failed', 'last_error': 'E_DEMO'}, True)
    return {'full':full, 'mixed':mixed, 'capped':capped, 'busy':busy, 'store':unreadable, 'client':None,
            'refused': {**full, **refused}, 'overdue':{**full, **overdue}}


def cards():
    from supervisor.worker_chat_lane import name_wake_on_admission
    from ouroboros.task_results import load_task_result, write_task_result
    def fields(row):
        return {k:row[k] for k in ('suggested_name','own_time_title') if k in row}
    meta = {'initiator':'consciousness', 'wake_cause':'own_clock'}
    task = {'id':'fixture-host', 'metadata':meta}
    frames, live, history = [], [], []
    with TemporaryDirectory(prefix='2293-fixture-') as folder:
        root = Path(folder)
        name_wake_on_admission(root, task, frames.append)
        stored = load_task_result(root, task['id'])
        assert frames == [dict(type='task_named',task_id=task['id'],**fields(stored))]
        assert stored['own_time_title'] is True and stored['suggested_name'] == OLD
        records = [(task['id'], stored)]
        for control, title in [('fixture-authored',EXACT),('fixture-legacy',OLD)]:
            row = write_task_result(root, control, 'running', suggested_name=title, metadata=meta)
            assert 'own_time_title' not in row
            frames.append(dict(type='task_named',task_id=control,**fields(row)))
            records.append((control,row))
        renamed = write_task_result(root, task['id'], 'running', suggested_name=EXACT, wake_summary=EXACT, metadata=meta)
        assert renamed['own_time_title'] is False
        for i, (task_id, row) in enumerate(records):
            common = {'chat_id':1, 'task_id':task_id, 'ts':NOW, 'role':'assistant', 'initiator':'consciousness',
                      'is_progress':True, 'content':f'Fixture narration {i+1}.', 'text':f'Fixture narration {i+1}.',
                      'narration':True, 'model':'fixture-model'}
            live.append(common)
            history.append(dict(common, **fields(row), row_id=i+1))
    return frames, live, history, dict(type='task_named', task_id=task['id'], **fields(renamed))


MIXED_COVERAGE = 'The latest {own} of its own wakes and {places} wakes in places that reached a model call in the last 48 h'
FAILED_HEADLINE = 'The last wake-up failed ({reason}); next attempt at {time}, backing off.'
DICTIONARY = {key:{'text':target, 'provenance':'imported'} for key,target in {
    'code:task.title.own_time':TITLE_RU,
    'Own time':'НЕ ПЕРЕВОДИТЬ СОХРАНЁННОЕ ИМЯ',
    'Wakes that reached a model call in the last 48 h':'Пробуждения с вызовом модели за последние 48 ч',
    MIXED_COVERAGE:'Последние {own} собственных пробуждений и {places} в местах с вызовом модели за 48 ч',
    'The latest {count} wakes that reached a model call in the last 48 h':'Последние {count} пробуждений с вызовом модели за 48 ч',
    'Recent wakes could not be read: usage ledger busy.':'Не удалось прочитать пробуждения: журнал расходов занят.',
    'Recent wakes could not be read: {store} store busy.':'Не удалось прочитать пробуждения: хранилище {store} занято.',
    'code:consciousness.wakes_unavailable':'Сервер пока не показывает недавние пробуждения.',
    FAILED_HEADLINE:'Последнее пробуждение завершилось ошибкой ({reason}); следующая попытка в {time}, интервал увеличен.',
    'The last wake-up failed ({reason}); next attempt due since {time}, backing off.':'Последнее пробуждение завершилось ошибкой ({reason}); новая попытка ожидается с {time}, интервал увеличен.',
    'The last wake-up was refused ({reason}); next attempt at {time}.':'Последнее пробуждение отклонено ({reason}); следующая попытка в {time}.',
    'The last wake-up was refused ({reason}); next attempt due since {time}.':'Последнее пробуждение отклонено ({reason}); новая попытка ожидается с {time}.',
}.items()}
LATE_DICTIONARY = {key:{'text':target, 'provenance':'imported'} for key,target in {
    FAILED_HEADLINE:'Пробуждение не удалось ({reason}); повтор в {time}, интервал увеличен.',
    MIXED_COVERAGE:'За 48 ч: {own} собственных пробуждений и {places} в местах с вызовом модели.',
    'code:task.title.subagent':'Помощник',
}.items()}


def validate_inputs(feeds):
    data = feeds['dashboard']
    for variant in ('full','refused','overdue'):
        notice = data[variant]['detail_notice']
        assert 'E_DEMO' not in notice['template'] and 'E_DEMO' in notice['values']['reason']
        assert notice['template'].format(**notice['values']) == data[variant]['detail']
        assert notice['values']['time'] == ('13:57 (UTC+00:00)' if variant == 'overdue' else '14:27 (UTC+00:00)')
    for variant in ('full','mixed','capped','busy','store'):
        notice = data[variant]['recent_wakes_coverage_notice']
        assert notice['template'].format(**notice['values']) == data[variant]['recent_wakes_coverage']
    assert data['mixed']['recent_wakes_coverage_notice']['values'] == {'own':'30', 'places':'20'}
    assert data['store']['recent_wakes_coverage_notice']['values'] == {'store':'E_STORE_DEMO'}
    print('2293_INPUTS_OK')


def validate_screens(results):
    live, history, english = (results[k] for k in ('live-ru','history-ru','history-en'))
    for cases, expected in ((live,TITLE_RU),(history,TITLE_RU),(english,OLD)):
        assert not cases['page_errors'], cases['page_errors']
        assert [v['name'] for v in cases['full']['titles'].values()] == [expected,EXACT,OLD], cases['full']['titles']
        assert all(v['visible'] for v in cases['full']['titles'].values()), cases['full']['titles']
        for key, r in cases.items():
            if key == 'page_errors':
                continue
            assert not r['errors']
            assert not any(any(token in entry['key'] for token in ('E_DEMO','E_STORE_DEMO','14:27','13:57'))
                           or entry['key'] == 'Own time' for entry in r['misses']), r['misses']
    assert live['renamed']['titles']['fixture-host']['name'] == EXACT
    assert live['full']['summary'].startswith('Последнее пробуждение завершилось ошибкой (E_DEMO "paper" & <literal>)')
    assert '14:27 (UTC+00:00)' in live['full']['summary'] and '13:57 (UTC+00:00)' in live['overdue']['summary']
    assert live['refused']['summary'].startswith('Последнее пробуждение отклонено (E_DEMO_REFUSED)')
    assert live['full']['caption'].startswith('Пробуждения с вызовом')
    assert live['capped']['caption'].startswith('Последние 50 пробуждений')
    assert live['mixed']['caption'].startswith('Последние 30 собственных пробуждений и 20')
    assert live['busy']['warning'].startswith('Не удалось прочитать пробуждения: журнал расходов занят')
    assert live['store']['warning'].startswith('Не удалось прочитать пробуждения: хранилище E_STORE_DEMO занято')
    assert live['client']['warning'] == 'Сервер пока не показывает недавние пробуждения.'
    print('2293_DOM_OK')


def validate_late_dictionary(witness):
    before, after = witness['before'], witness['after']
    assert witness['event'] == {'language': 'ru', 'english': False, 'revision': 4}, witness
    assert not witness['errors'], witness['errors']
    assert before['reads']['dashboard'] > 0 and after['reads'] == before['reads'], witness
    for phase, entries in [(before, DICTIONARY), (after, LATE_DICTIONARY)]:
        assert phase['lang'] == 'ru' and phase['dashboardVisible'] and phase['childrenVisible'], phase
        assert phase['summary'] == entries[FAILED_HEADLINE]['text'].format(
            reason='E_DEMO "paper" & <literal>', time='14:27 (UTC+00:00)'), phase
        assert phase['caption'] == entries[MIXED_COVERAGE]['text'].format(own=30, places=20), phase
        assert phase['selected'] == 'Example place' and phase['anchored'], phase
        assert phase['parentIds'] == ['fixture-host', 'fixture-host'], phase
    assert before['row'] and before['row'] == after['row'] and witness['sameRow'] and witness['samePosition'], witness
    assert before['titles'] == ['Subagent (missing-)', 'Subagent (literal-)'], before
    assert after['titles'] == ['Помощник (missing-)', 'Subagent (literal-)'], after
    assert witness['sameCards'] and witness['sameLiteral'], witness


def main(label):
    copied = REPO / 'web'
    assert copied.is_dir(), REPO
    frames, live, history, rename = cards()
    feeds = dict(entries=DICTIONARY, lateEntries=LATE_DICTIONARY, dashboard=snapshots(),
                 frames=frames, live=live, history=history, rename=rename)
    validate_inputs(feeds)
    if label == '--data-only':
        return
    html = (ART / '2293-dom-inert.html').read_text(encoding='utf-8').replace('__INPUT__', json.dumps(feeds, ensure_ascii=False).replace('<','\\u003c'))

    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, *_): pass
        def do_GET(self):
            if self.path.startswith('/fixture'):
                self.send_response(200)
                self.send_header('Content-Type','text/html; charset=utf-8')
                self.end_headers()
                self.wfile.write(html.encode())
            else:
                super().do_GET()

    output = ART / label
    output.mkdir(exist_ok=False)
    (output / 'input.json').write_text(json.dumps(feeds, ensure_ascii=False, indent=2), encoding='utf-8')
    with ThreadingHTTPServer(('127.0.0.1',0), partial(Handler,directory=str(copied))) as srv:
        t = Thread(target=srv.serve_forever, daemon=True); t.start()
        url = f'http://127.0.0.1:{srv.server_port}'
        results = {}
        late = None
        try:
            with sync_playwright() as p:
                browser = getattr(p, os.environ['OUROBOROS_UI_BROWSER_ENGINE']).launch(headless=True)
                try:
                    for mode,lang in [('live','ru'),('history','ru'),('history','en')]:
                        page = browser.new_page(viewport={'width':1160,'height':1216}, timezone_id='UTC', service_workers='block')
                        page.route('**/*', lambda r: r.continue_() if r.request.url.startswith(url+'/') else r.abort())
                        seen_errors = []
                        page.on('pageerror', lambda err: seen_errors.append(str(err)))
                        page.goto(url+'/fixture'); page.wait_for_function('window.ready === true')
                        page.evaluate('([surface,language]) => loadCards(surface, language)', [mode,lang])
                        marks = {}
                        iterations = ['full','refused','busy','store','client','overdue','capped','mixed'] if (mode,lang)==('live','ru') else ['full']
                        for item in iterations:
                            page.evaluate('dashboardVariant', item)
                            marks[item] = page.evaluate('readScreens')
                            screens = {('live','ru','full'):[('headline','.consciousness-headline-state'),('caption','[data-cx-wake-coverage] p'),('live-cards','#chat-messages')],
                                       ('live','ru','store'):[('store','[data-cx-wake-notice] p')],
                                       ('history','ru','full'):[('history-cards','#chat-messages')]}
                            for filename, selector in screens.get((mode,lang,item), []):
                                page.locator(selector).first.screenshot(path=str(output / (filename+'.png')),timeout=5000)
                        if mode=='live':
                            page.evaluate('ownRename()'); marks['renamed'] = page.evaluate('readScreens')
                            late = page.evaluate('lateDictionary')
                            print('2293_LATE_DICTIONARY', json.dumps(late, ensure_ascii=False))
                            for name, selector in (
                                ('late-headline', '#dashboard .consciousness-headline'),
                                ('late-children', '.chat-live-card[data-task-id="fixture-host"]'),
                            ):
                                try:
                                    page.locator(selector).screenshot(path=str(output / (name + '.png')), timeout=5000)
                                except BrowserError:
                                    pass  # The separate frame gate reports missing evidence; the assertions still run.
                        marks['page_errors'] = seen_errors
                        results[f'{mode}-{lang}'] = marks
                        page.close()
                finally:
                    browser.close()
        finally:
            srv.shutdown(); t.join(3)
    (output / 'observed.json').write_text(json.dumps({**results, 'late-dictionary': late}, ensure_ascii=False, indent=2), encoding='utf-8')
    for mode,cases in results.items():
        for case,r in cases.items():
            if case=='page_errors': print(mode,'PAGE_ERRORS',r); continue
            print(mode,case,r['summary'],r['caption'],r['warning'],[(k,v and (v['name'] or v['text'][:120])) for k,v in r['titles'].items()])
    validate_screens(results)
    validate_late_dictionary(late)


import pytest

pytestmark = pytest.mark.ui_browser

@pytest.mark.parametrize('engine', ['chromium', 'webkit'])
def test_inert(engine, tmp_path):
    assert os.environ['OUROBOROS_UI_BROWSER_ENGINE'] == engine
    out = tmp_path / 'inert'
    try:
        main(str(out))
    finally:
        dest = Path(os.environ['OUROBOROS_UI_EVIDENCE_DIR'])
        for label in ('headline', 'caption', 'live-cards', 'store', 'history-cards', 'late-headline', 'late-children'):
            png = out / (label + '.png')
            if png.is_file():
                (dest / ('inert-' + label + '.png')).write_bytes(png.read_bytes())


if __name__ == '__main__':
    main(sys.argv[1])
