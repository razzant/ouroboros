"""Synthetic browser check for the card and work list."""
import json, os, sys, subprocess
from pathlib import Path
from contextlib import contextmanager
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path.cwd()))
out=Path(sys.argv[1]); tree=sys.argv[2]; engine=sys.argv[3]
assert engine in ('webkit','chromium') and not os.environ.get('OUROBOROS_UI_BROWSER_EXECUTABLE')
assert subprocess.check_output(['git','write-tree'],text=True).strip()==tree
subprocess.run(['git','diff','--quiet'],check=True)
os.environ.update(OUROBOROS_UI_BROWSER_ENGINE=engine,OUROBOROS_RUN_UI_SMOKE='1')
from playwright.sync_api import expect,sync_playwright
from ouroboros.gateway.completion_gist import short_gist
from ouroboros.gateway.ws import _encode
from tests import test_subscription_setup_browser as setup, test_task_card_b_browser as cards, test_room_work_browser as room_work
from tests._work_projection_shared import with_work_fields
out.mkdir(parents=True,exist_ok=False); report={}
summary='Проверил оба формата, в т. ч. таблицы. Ошибок нет.'
opening='Проверил оба формата, в т. ч. таблицы.'
TITLE='Отчёт о таблицах'


def lines(target):
    return target.evaluate('''element => {
        const walk = document.createTreeWalker(element, NodeFilter.SHOW_TEXT), tops = new Set();
        while (walk.nextNode()) {
           const rg = document.createRange(); rg.selectNodeContents(walk.currentNode);
           for (const r of rg.getClientRects()) tops.add(Math.round(r.top));
        }
        const b = element.getBoundingClientRect();
        return {text: element.innerText, rows: tops.size, width: Math.round(b.width), height: Math.round(b.height),
                spill: document.documentElement.scrollWidth - document.documentElement.clientWidth};
    }''')

def snapshot(page, name, target):
    target.scroll_into_view_if_needed(timeout=5000)
    cards._settle(page)
    report[name] = lines(target)
    page.screenshot(path=str(out / f'{name}.png'), animations='disabled', timeout=7000)

def open_worklist(page, task):
    if not page.locator(f'.rw-row[data-id="{task}"] .rw-focus:visible').count():
        page.locator('.rw-trigger:visible').first.click(timeout=5000)
    return page.locator(f'.rw-row[data-id="{task}"] .rw-focus:visible').first

def completion_cards(pw):
    state = {'supervisor_ready': True, 'active_chat_activities_complete': True, 'active_chat_activities': cards.CENSUS[-1:]}
    start = [cards._say('w-root','Сверяю оба формата.', cards._at('22:47'), suggested_name=TITLE, cancelable=True)]
    raw = cards._done('w-root', cards._at('22:59'), tool_calls=2, wake_summary=summary, suggested_name=TITLE)
    done = [(raw[0], json.loads(_encode({**raw[1], 'type':'log'})))]
    idle = {'supervisor_ready': True, 'active_chat_activities_complete': True, 'active_chat_activities': []}
    with cards.card_room(pw, engine, 'dark', 1087, 740, state=state) as room:
        page = room['page']
        card = page.locator('#chat-messages > .chat-live-card[data-task-id="w-root"]')
        line = card.locator('[data-live-activity]').first
        room['emit'](start)
        expect(card).to_be_visible(timeout=5000)
        page.locator('.rw-trigger:visible').first.click(timeout=5000)
        expect(page.locator('.rw-row[data-id="w-root"]:visible').first).to_be_visible(timeout=5000)
        room['state'].update(idle)
        page.evaluate('s => chat.hydrateStateSnapshot(s)', with_work_fields(idle))
        room['emit'](done)
        expect(line).to_have_text(opening, timeout=5000)
        assert room['facts']('w-root')['title'] == TITLE
        row = open_worklist(page, 'w-root')
        expect(row).to_have_text(opening, timeout=5000)
        snapshot(page, 'closing-list-live', row)
        page.keyboard.press('Escape')
        snapshot(page, 'closing-card-live', line)
        room['rows'][:] = cards._history(start + [(raw[0], raw[1])])
        room['rows'][:] = [short_gist(x) for x in room['rows']]
        room['load']()
        expect(line).to_have_text(opening, timeout=6500)
        assert room['facts']('w-root')['title'] == TITLE
        snapshot(page, 'closing-card-reload', line)

def project_latest():
    project = room_work.PROJECT
    chat_id = project['chat_id']
    start = room_work.progress('pt', 'Сверяю форматы.', 20, suggested_name=TITLE, chat_id=chat_id)
    raw = dict(chat_id=chat_id, role='system', task_id='pt', system_type='task_summary', status='completed',
               task_terminal_status='completed', ts=cards._at('22:59'), wake_summary=summary, text='',
               suggested_name=TITLE, outcome_axes={'lifecycle':{'status':'completed'},'execution':{'status':'ok'}})
    assert raw['wake_summary'] == summary
    with contextmanager(setup.subscription_ui.__wrapped__)() as ui:
        transport = room_work.Transport(ui['page'], projects=[project], history={1:[], chat_id:[start, short_gist(raw)]},
                                        details={'pt':short_gist(raw)})
        page = room_work.open_app(ui, transport, viewport={'width':1087,'height':740})
        page.set_default_timeout(8000)
        room_work.open_project(page, project)
        room_work.trigger(page, 'project').click(timeout=6500)
        line = page.locator('#project-panel .rw-row[data-id="pt"] .rw-focus:visible').first
        expect(line).to_have_text(opening, timeout=6500)
        snapshot(page, 'closing-list-reload', line)


with sync_playwright() as pw: completion_cards(pw)
project_latest()
assert len(report)==4 and all(v['text']==opening and v['spill']<=1 for v in report.values()),report
(out/'card-list.json').write_text(json.dumps(dict(tree=tree,engine=engine,checks=report),ensure_ascii=False,indent=2))
print('4054_CARD_LIST_FULL_OK',engine,tree)
