"""Activity on the supported server: reread a queue and then a dictionary without losing the reader's
selected word, keyboard focus or expanded row. All task names, failures and translation entries are fixtures.
"""
import json
import re
from pathlib import Path

import pytest

from ouroboros import i18n_memory as memory
from ouroboros.gateway.ui_i18n import memory_payload
from ouroboros.project_admission import project_hold_fact
from ouroboros.test_evidence import diagnostic_directory
from tests import test_room_work_browser as rw
from tests.test_room_work_branches_browser import BranchTransport

subscription_ui = rw.subscription_ui
pytestmark = pytest.mark.ui_browser
SENDER, PEER, HELD = 'Cedar Example Agent', 'Peer sync', 'Shelf check'
WORD = (5, 9, 'sync')  # the reader's word: a Range inside the work's own name, in its one Text node
ORDER = 'Compare the two dated notebook summaries, then return the useful difference.'
DETAIL = 'Shelf note 7: the morning list could not be read yet'  # the host's own words beside its closed sentence
PINNED = ('code:work.because.project_admission', 'Проверяем проект')  # the owner's wording, set before the page opens
# The held row's own line already says its Project hold (gateway/work_status.py classify_member: because[0] is
# project_admission with the hold's label), so Activity says that label once, in the owner's wording, and the host's
# detail after it as written (web/modules/activity.js labelShown); `label: detail` is only for a line saying another reason.
HELD_LINE = f'{PINNED[1]} · {DETAIL}'
# In no miss request, whole or in part, its source fields included: the peer, the names, the order, the detail.
FORBIDDEN = (SENDER, PEER, HELD, ORDER, DETAIL, 'Cedar Example', 'Shelf note', 'morning list', 'notebook summaries',
             'useful difference')
QUEUE = re.compile(r'/api/tasks\?queue_only=1$')
ROW = '[data-activity-section="queue"] .activity-row[data-row-key="tg-peer"]'
READER = """(row) => { const r = window.__reader, s = getSelection(), range = s.rangeCount === 1 ? s.getRangeAt(0) : null;
    const now = document.querySelector(row), name = now?.querySelector('.activity-name');
    return { row: now === r.row, name: name === r.name, text: name?.firstChild === r.text && r.text.isConnected,
        start: range && range.startContainer === r.text ? range.startOffset : -1,
        end: range && range.endContainer === r.text ? range.endOffset : -1, word: s.toString(),
        open: now?.querySelector('details') === r.details && r.details.open, focus: document.activeElement === r.summary }; }"""
PLACE = {'row': True, 'name': True, 'text': True, 'start': WORD[0], 'end': WORD[1], 'word': WORD[2], 'open': True,
         'focus': True}


@pytest.fixture(params=['chromium', 'webkit'])
def tg_ui(request, monkeypatch):
    monkeypatch.setenv('OUROBOROS_UI_BROWSER_ENGINE', request.param)
    ui = request.getfixturevalue('subscription_ui')  # skips unless OUROBOROS_RUN_UI_SMOKE=1
    return {**ui, 'engine': request.param}


def test_activity_keeps_the_readers_word_and_a_hold_detail_as_written_through_a_dictionary(tg_ui, tmp_path):
    from playwright.sync_api import expect

    page, engine = tg_ui['page'], tg_ui['engine']
    narrow = engine == 'chromium'
    wait = {'state': 'waiting', 'task_attempt': 1, 'peer_question': {'sender': SENDER}}
    hold = project_hold_fact({'_project_admission_restore_hold': {'reason': 'project_routing_fence_lookup_failed',
                                                                   'detail': DETAIL}})
    drive = tmp_path / 'dictionary'
    memory.update_memory(drive, 'ru', lambda doc: memory.set_owner_entry(doc, PINNED[0], {'text': PINNED[1]}), create=True)
    own_time, own_time_ru = 'Own time', 'Своё время'
    title_key = 'code:task.title.own_time'
    wake_titles = (('tg-clock-title', 1, True), ('tg-author-title', 1, False), ('tg-stale-title', 2, True))
    activities = [rw.activity('tg-peer', owner_wait=wait, suggested_name=PEER),
                  rw.activity('tg-held', 'queued', suggested_name=HELD, project_admission_hold=hold)]
    # The wire carries the title of census attempt 1. The separate queue read may be on attempt 2.
    activities.extend(rw.activity(key, attempt=1, suggested_name=own_time,
                                  run_title={'text': own_time, 'task_attempt': 1,
                                             **({'own_time_title': True} if stamped else {})})
                      for key, _, stamped in wake_titles)
    transport = BranchTransport(page, i18n=memory_payload(drive, 'ru'), activities=activities)
    transport.raw['tg-peer'] = {'running': True, 'owner_wait': wait}
    works = {work['episode']['task_id']: work for work in transport.body()['works']}
    reasons = works['tg-peer']['because'][0], works['tg-held']['because'][0]
    fields = ('sender' in reasons[0], 'hold' in reasons[1], 'kind' in hold)
    assert fields == (False, False, False), 'the selected server provides these reasons as literal text'
    requests, phase = [], ['cold']  # every miss request's whole JSON, in order, by the phase it was sent in
    page.route('**/api/ui/i18n/missing', lambda route: (requests.append((phase[0], route.request.post_data or '{}')),
                                                        route.fallback()))
    rw.open_app(tg_ui, transport, viewport={'width': 390, 'height': 844} if narrow else {'width': 1050, 'height': 679},
                theme='dark' if narrow else 'light')
    page.wait_for_function("() => document.documentElement.lang === 'ru'")
    reads = {'queue': 0, 'kept': 0, 'schedules': 0}
    queue = {'queue': {'pending': [], 'running': [
        {'id': 'tg-peer', 'type': 'task', 'attempt': 1, 'task': {'id': 'tg-peer', 'suggested_name': PEER, 'objective': ORDER}},
        {'id': 'tg-held', 'type': 'task', 'attempt': 1, 'task': {'id': 'tg-held', 'suggested_name': HELD,
                                                                 'project_admission_hold': hold}}]}}
    queue['queue']['running'].extend(
        {'id': key, 'type': 'task', 'attempt': attempt, 'task': {'id': key,
             'suggested_name': 'Wake without a retained name' if key == 'tg-clock-title' else own_time}}
        for key, attempt, _ in wake_titles)

    def answer(name, body):
        def fulfil(route):
            reads[name] += 1
            route.fulfill(json=body)
        return fulfil

    for name, pattern, body in (('queue', QUEUE, queue), ('kept', '**/api/services/kept', {'services': []}),
                                ('schedules', '**/api/schedules', {'tasks': []})):
        page.route(pattern, answer(name, body))
    if narrow:
        page.locator('[data-mobile-nav-toggle]').first.click()
    page.locator('#primary-sidebar [data-nav-page="dashboard"]').click()
    page.locator('[data-dashboard-tab="activity"]').click()
    section = page.locator('[data-activity-section="queue"]')
    peer, held = (section.locator(f'.activity-row[data-row-key="{key}"]') for key in ('tg-peer', 'tg-held'))
    expect(peer.locator('.activity-name')).to_have_text(PEER)
    expect(peer.locator('.activity-sub')).to_contain_text(f"Waiting for {SENDER}'s answer")
    held_line = held.locator('.activity-sub')
    expect(held_line).to_contain_text(HELD_LINE)
    expect(section).not_to_have_attribute('aria-busy', 'true')
    assert held_line.inner_text().count(PINNED[1]) == 1, 'the hold is said once, by its own line'
    titles = {key: section.locator(f'.activity-row[data-row-key="{key}"] .activity-name')
              for key, _, _ in wake_titles}
    for title in titles.values():
        expect(title).to_be_visible()
        expect(title).to_have_text(own_time)
    details = peer.locator('details[data-open-key="order:tg-peer"]')
    summary = details.locator('summary')
    summary.focus()
    summary.press('Enter')
    expect(details).to_have_js_property('open', True)
    expect(details.locator('.activity-order')).to_have_text(ORDER)
    page.evaluate("""([row, from, to]) => {  // the reader's word, inside the work's own name
        const now = document.querySelector(row), name = now.querySelector('.activity-name'), text = name.firstChild;
        const range = document.createRange();
        range.setStart(text, from);
        range.setEnd(text, to);
        getSelection().removeAllRanges();
        getSelection().addRange(range);
        window.__reader = { row: now, name, text, details: now.querySelector('details'), summary: now.querySelector('summary') };
    }""", [ROW, WORD[0], WORD[1]])
    assert page.evaluate(READER, ROW) == PLACE, 'before the dictionary: the word selected, the fold open, the focus on it'
    rw.settle_frames(page)

    def flush():
        return page.evaluate("""async () => { const i = await import('/static/modules/i18n.js');
            for (let batch = 0; batch < 8 && i.pendingMisses().length; ++batch) await i.flushMisses();
            return i.pendingMisses().length; }""")

    def sent(when):
        return [json.loads(text) for at, text in requests if at == when]

    assert flush() == 0
    cold = sent('cold')
    cold_keys = {item['key'] for payload in cold for item in payload.get('items', [])}
    assert cold and 'code:task.chip.waiting' in cold_keys and PINNED[0] not in cold_keys, cold_keys
    def add_dictionary(doc):
        memory.apply_generated(doc, {
            'code:task.chip.waiting': {'text': 'Ожидает'}, "Waiting for {name}'s answer": {'text': 'Ожидает ответа от {name}'},
            PINNED[0]: {'text': 'Ждёт проверки'}, title_key: {'text': own_time_ru}}, model='offline-fixture',
            sources={'code:task.chip.waiting': 'Waiting', PINNED[0]: hold['label'], title_key: own_time})
        return doc

    memory.update_memory(drive, 'ru', add_dictionary)
    pinned = memory.load_memory(drive, 'ru')['entries'][PINNED[0]]
    assert (pinned['text'], pinned['provenance']) == (PINNED[1], 'owner'), 'the owner wording stays as set'
    before = {**reads, 'state': transport.state_reads}
    phase[0] = 'warm'
    transport.i18n = memory_payload(drive, 'ru')
    transport.send({'type': 'ui_i18n_updated'})
    reason = f"Waiting for {SENDER}'s answer"  # the phrase supplied by this producer is literal
    expect(peer.locator('.activity-sub')).to_contain_text(f'Ожидает · {reason}')
    expect(held_line).to_contain_text(HELD_LINE)
    expect(held_line).not_to_contain_text("Ждёт проверки")  # the generated wording never replaces the owner's
    for key, title in titles.items():
        expect(title).to_have_text(own_time_ru if key == 'tg-clock-title' else own_time)
    assert held_line.inner_text().count(PINNED[1]) == 1, 'after the dictionary the hold is still said once'
    rw.settle_frames(page)
    assert flush() == 0
    assert page.evaluate(READER, ROW) == PLACE, 'the same word in the same Text node, the fold open, the focus kept'
    assert {**reads, 'state': transport.state_reads} == before, 'a dictionary reads no Activity list and no /api/state'
    warm = sent('warm')
    leaks = [(at, word) for at, text in requests for word in FORBIDDEN if word in text]
    assert leaks == [], leaks
    assert not transport.posts, transport.posts
    evidence = diagnostic_directory(Path(tmp_path) / 'frames', f'activity-r2-stage1-{engine}', publish=True)
    page.screenshot(path=str(evidence / f'activity-stage1-{engine}.png'))
    (evidence / 'observed.json').write_text(json.dumps({
        'stage': 'supported', 'engine': engine, 'producer_fields': dict(zip(('peer_sender', 'hold_reason', 'hold_kind'), fields)),
        'cold_requests': len(cold), 'cold_payloads': cold, 'warm_requests': len(warm), 'warm_payloads': warm,
        'reads_before_dictionary': before, 'pinned': pinned, 'reader': PLACE,
        'visible_run_titles': {key: title.text_content() for key, title in titles.items()}},
        indent=2, ensure_ascii=False), encoding='utf-8')
