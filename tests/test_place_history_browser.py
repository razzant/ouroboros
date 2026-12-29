"""Real Skills -> Place -> conversation consumer. Synthetic producers and real GET APIs only.

Every browser request is intercepted; no live server, provider, or model is contacted.
Run under scripts/safe_test.py with OUROBOROS_RUN_UI_SMOKE=1, -m ui_browser.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from tests._skills_page_harness import URL, _document, fixture, open_place_sheet, open_rows, open_skills, skills_browser as skills_browser
from tests.place_history_scenario import scenario

pytestmark = [pytest.mark.ui_browser]
MATRIX = [(engine, width, theme) for engine in ('chromium', 'webkit') for width in (1280, 390) for theme in ('light', 'dark')]


@pytest.mark.parametrize('engine,width,theme', MATRIX)
def test_skills_place_reader_drafts_facts_and_teardown(skills_browser, tmp_path, monkeypatch, engine, width, theme):
    client, place, task, _ = scenario(tmp_path, monkeypatch)
    skill = fixture('extensions_fix_r1.json')['skills'][0]
    skill.update(name='bridge', description='Synthetic connector for captured conversations.', connects=['chat'], install=None)
    evidence = Path(os.environ.get('OUROBOROS_UI_EVIDENCE_DIR', str(tmp_path / 'evidence')))
    evidence.mkdir(parents=True, exist_ok=True)
    browser = getattr(skills_browser, engine).launch(headless=True)
    page = browser.new_page(viewport={'width': width, 'height': 844 if width == 390 else 900}, device_scale_factor=1)
    errors = []
    page.on('pageerror', lambda error: errors.append(str(error)))
    skills = open_skills(page, extensions=[skill])
    page.route(URL, lambda route: route.fulfill(content_type='text/html; charset=utf-8',
        body=_document().replace('<head>', '<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">')))
    def api(request):
        assert request.method == 'GET', request.url
        url = urlsplit(request.url)
        response = client.get(url.path + ('?' + url.query if url.query else ''))
        return response.status_code, response.json()
    skills.answers['/api/places'] = api
    rooms_path = f'/api/places/{place.place_id}/rooms'
    skills.answers[rooms_path] = api
    skills.answers['/api/chat/history'] = api
    prefix = f'{engine}-{width}-{theme}'
    observations = {'synthetic': True, 'engine': engine, 'version': browser.version, 'viewport': [width, 844 if width == 390 else 900], 'theme': theme}
    def capture(scene, subject):
        page.screenshot(path=str(evidence / f'{prefix}-{scene}.png'))
        # Optional read-only design measurement retained beside the QA directory.
        measure_path = evidence.parent / 'ui-measure.js'
        if measure_path.is_file():
            measure = measure_path.read_text()
            observations.setdefault('measurements', {})[scene] = page.evaluate(f'({measure})({json.dumps({"subject":subject})})')
    try:
        page.goto(URL, wait_until='networkidle')
        page.add_script_tag(url='/static/purify.min.js')
        page.add_script_tag(url='/static/marked.min.js')
        page.add_style_tag(url='/static/settings.css')
        page.add_style_tag(url='/static/consciousness.css')
        page.evaluate("({theme,width}) => { document.documentElement.classList.add('ouro-ui'); document.documentElement.dataset.theme=theme; document.documentElement.dataset.layout=width < 720 ? 'stack' : 'docked'; }", {'theme': theme, 'width': width})
        card = page.locator('.skills-card[data-skill="bridge"]')
        open_rows(page)
        card.locator('.skills-card-name').click()
        details = page.locator('.skills-detail-sheet')
        pointer = details.locator('[data-circles-open]')
        pointer.wait_for()
        # The connector's places live in Circles: its sheet counts them and points there, with no list of its own.
        assert ' '.join(pointer.locator('xpath=..').inner_text().split()) == '2 places · Circles'
        assert details.locator('[data-place-open]').count() == 0
        assert details.locator('[data-sheet-action="open_place"]').count() == 0
        # The sections the sheet draws: a slot it keeps hidden until it has something to say (sign-ins) has no box.
        observations['connector_sections'] = details.locator('.skills-sheet-section:not([hidden])').evaluate_all('''nodes => nodes.map(el => {
            const box=el.getBoundingClientRect(); return {heading:el.querySelector('h3')?.textContent,x:box.x,width:box.width};
        })''')
        sections = observations['connector_sections']
        assert all(abs(section['x'] - sections[0]['x']) <= 1 for section in sections), sections
        assert all(abs(section['width'] - sections[0]['width']) <= 1 for section in sections), sections
        capture('connector', '.skills-detail-sheet')
        page.evaluate("window.circlesAsked = []; window.addEventListener('ouro:open-circles', event => window.circlesAsked.push(event.detail))")
        pointer.click()
        page.wait_for_function("document.querySelectorAll('.skills-detail-sheet').length === 0")
        assert page.evaluate('window.circlesAsked') == [{}], 'the pointer asks for Circles and leaves the connector sheet'
        open_place_sheet(page, place.place_id)
        sheet = page.locator('.place-sheet')
        room = sheet.locator('[data-place-room]').first
        room.wait_for()
        assert page.locator('dialog[open]').count() == 1
        # Its context and conversations come first; the readiness line (the connector's status) precedes the state.
        assert sheet.locator('[data-place-section]').evaluate_all("nodes => nodes.map(n=>n.dataset.placeSection).slice(0,4)") == ['circle', 'conversations', 'readiness', 'state']
        capture('settings', '.place-sheet')
        note = sheet.locator('[data-place-draft="note"]')
        sheet.locator('[data-place-act="add-note"]').click()  # local validation, no write
        note.fill('Unsaved private note')
        sheet.locator('[data-place-draft="folder"]').fill('/synthetic/draft-folder')
        sheet.locator('.place-more summary').click()
        sheet.locator('[data-place-draft="model"]').fill('draft/model')
        sheet.locator('[data-place-act="add-mine"]').click()
        sheet.locator('[data-place-draft="actorId"]').fill('draft-account')
        sheet.locator('[data-place-draft="actorLabel"]').fill('Draft Private Name')
        room.click()
        sheet.locator('.place-convo-row').first.wait_for()
        assert page.locator('dialog[open]').count() == 1
        assert sheet.locator('textarea:visible, input:visible').count() == 0
        text = sheet.locator('.place-convo').inner_text()
        for expected in ('Ouroboros', 'System', 'Maya Private', '(you)', 'Focus started', 'Heard while Paused', 'Delivery not confirmed', 'Accepted by service; delivery not confirmed', 'Delivered', 'Delivery failed', 'Delivery outcome unknown', 'Reply held.'):
            assert expected in text, (expected, text)
        assert 'PRIVATE THOUGHT' not in text and 'TECHNICAL EVIDENCE' not in text
        assert sheet.locator('.is-assistant .place-convo-who').all_text_contents() == ['Ouroboros'] * sheet.locator('.is-assistant').count()
        assert sheet.locator('.is-assistant strong').count() >= 2
        assert sheet.locator('.place-convo img').count() == 0
        capture('conversation', '.place-convo')
        observations['geometry'] = sheet.evaluate('''el => {
            const body=el.querySelector('[data-place-body]'); const box=el.getBoundingClientRect();
            return {width:innerWidth,scrollWidth:document.documentElement.scrollWidth,body:[body.clientWidth,body.scrollWidth],
                sheet:{x:box.x,y:box.y,right:box.right,bottom:box.bottom},
                controls:[...el.querySelectorAll('button')].filter(b=>b.getClientRects().length).map(b=>({text:b.textContent,height:b.getBoundingClientRect().height}))};
        }''')
        assert observations['geometry']['scrollWidth'] <= width
        assert observations['geometry']['body'][1] <= observations['geometry']['body'][0] + 1
        assert observations['geometry']['sheet']['x'] >= 0
        assert observations['geometry']['sheet']['right'] <= width + 1
        # A real external Place event repaints settings behind the reader; history focus stays put.
        page.evaluate("""async raw => {
            const {normalizePlace,PLACES_CHANGED_EVENT}=await import('/static/modules/consciousness_api.js');
            window.dispatchEvent(new CustomEvent(PLACES_CHANGED_EVENT,{detail:{place:normalizePlace({...raw,state:'paused'})}}));
        }""", next(row for row in client.get('/api/places').json()['places'] if row['place_id'] == place.place_id))
        assert 'Paused now' in sheet.locator('[data-history-state]').inner_text()
        sheet.locator('[data-history-back]').click()
        assert note.input_value() == 'Unsaved private note'
        assert sheet.locator('[data-place-section="notes"] [role="status"]').inner_text() == 'Write the note first.'
        assert sheet.locator('.place-more').evaluate('el => el.open')
        for field, expected in [('folder', '/synthetic/draft-folder'), ('model', 'draft/model'), ('actorId', 'draft-account'), ('actorLabel', 'Draft Private Name')]:
            assert sheet.locator(f'[data-place-draft="{field}"]').input_value() == expected
        assert room.evaluate('el => document.activeElement === el')
        note.focus()
        note.evaluate('el => el.setSelectionRange(3,9)')
        page.evaluate("""async raw => {
            const {normalizePlace,PLACES_CHANGED_EVENT}=await import('/static/modules/consciousness_api.js');
            window.dispatchEvent(new CustomEvent(PLACES_CHANGED_EVENT,{detail:{place:normalizePlace(raw)}}));
        }""", next(row for row in client.get('/api/places').json()['places'] if row['place_id'] == place.place_id))
        assert note.evaluate('el => [document.activeElement === el,el.selectionStart,el.selectionEnd]') == [True, 3, 9]
        # Translation runs through production selectors. Authored names/text never become misses.
        room.click()
        sheet.locator('.place-convo-row').first.wait_for()
        translations = page.evaluate("""async () => {
            const i=await import('/static/modules/i18n.js'); window.misses=[];
            i.setMissTransport(payload=>{window.misses.push(payload); return Promise.resolve({ok:true})});
            i.applyPayload({language:'fr',english:false,revision:1,entries:{'Back to Place':{text:'Retour au lieu'}}});
            const translator=i.createTranslator(); translator.applyTo(document.body);
            await new Promise(r=>setTimeout(r,900)); return {misses:window.misses,text:document.querySelector('[data-history-back]').textContent};
        }""")
        assert translations['text'] == 'Retour au lieu'
        encoded = json.dumps(translations['misses'])
        assert 'Private' not in encoded and 'private' not in encoded and 'draft-folder' not in encoded, encoded
        # Shared app Back dispatches Escape; first Back returns to settings, second closes.
        page.evaluate("""async () => {const {createLayerStack}=await import('/static/modules/layers.js'); window.layers=createLayerStack(); window.layers.back();}""")
        assert sheet.locator('.place-convo').count() == 0 and note.input_value() == 'Unsaved private note'
        page.evaluate('window.layers.back(); window.layers.destroy()')
        assert page.locator('dialog.document-reader').count() == 0, page.evaluate("({dialogs:[...document.querySelectorAll('dialog')].map(el=>({open:el.open,html:el.outerHTML.slice(0,400)})),active:document.activeElement.outerHTML.slice(0,500)})")
        # Native close and Escape both dispose pending reads; late answers cannot remount content.
        for how in ('close', 'escape', 'button'):
            open_place_sheet(page, place.place_id)
            page.locator('[data-place-room]').first.wait_for()
            skills.hold.add('/api/chat/history')
            page.locator('[data-place-room]').first.click()
            skills.wait_for_request('/api/chat/history')
            if how == 'close':
                page.locator('.place-sheet').evaluate('el => el.close()')
            elif how == 'escape':
                page.keyboard.press('Escape')
                assert page.locator('.place-convo').count() == 0
                page.keyboard.press('Escape')
            else:
                page.locator('[data-place-close]').click()
            page.wait_for_function("document.querySelectorAll('dialog.document-reader').length === 0")
            skills.release('/api/chat/history', body={'messages': [], 'has_more': False, 'next_cursor': None, 'window': {'complete': True, 'truncated_by': []}})
            skills.hold.remove('/api/chat/history')
            assert page.locator('.place-convo').count() == 0
        assert skills.posts == [], skills.posts
        assert errors == [], errors
        observations['requests'] = skills.requests
        observations['pageerrors'] = errors
        (evidence / f'{prefix}.json').write_text(json.dumps(observations, indent=2))
    finally:
        observations['pageerrors'] = errors
        observations['requests'] = skills.requests
        observations['dialogs_at_end'] = page.locator('dialog').evaluate_all('nodes=>nodes.map(el=>({open:el.open,html:el.outerHTML.slice(0,800)}))')
        (evidence / f'{prefix}.json').write_text(json.dumps(observations, indent=2))
        skills.close(browser)
        client.close()


def _import_earlier(root, numbers, days_ago, import_id):
    """Earlier messages of the scenario's room through the real Host writer (``presence_history``)."""
    from datetime import datetime, timedelta, timezone

    from ouroboros.presence_admission import admit_presence_turn
    from ouroboros.presence_bindings import conversation_key
    from ouroboros.presence_history import parse_history_request, record_history
    now, key = datetime.now(timezone.utc).replace(microsecond=0), conversation_key('chat', 'qa', 'design', '')
    records = []
    for n in numbers:
        sent = (now - timedelta(days=days_ago - n)).isoformat()
        records.append({'event': {'source_event_id': f'qa-earlier-{n}', 'provider': 'chat', 'account_id': 'qa',
                                  'conversation_id': 'design', 'thread_id': '', 'conversation_key': key,
                                  'actor': {'platform_actor_id': 'maya', 'display_name': 'Maya Private'},
                                  'conversation': {'title': '#design-review private'},
                                  'message': {'message_id': f'e{n}', 'sent_at': sent}, 'text': f'Earlier message {n:03d}'},
                        'authorship': 'participant', 'source_timestamp': sent})
    admission = admit_presence_turn(drive_root=root, authenticated_transport_skill='bridge', provider='chat',
                                    account_id='qa', conversation_id='design')
    status, body = record_history(root, admission, parse_history_request({'import_id': import_id, 'records': records}))
    assert status == 200, body
    return {f'Earlier message {n:03d}': (now - timedelta(days=days_ago - n)).year for n in numbers}


@pytest.mark.parametrize('engine,width,theme', [('chromium', 1280, 'light'), ('webkit', 390, 'dark')])
def test_place_reader_reads_again_when_an_import_changes_its_room(skills_browser, tmp_path, monkeypatch, engine, width, theme):
    """The owner reads a room's live conversation while its first import lands. The next Load older is refused
    (409 history_view_changed: the room now reads by time); the reader reads the newest page afresh, keeps the
    shown rows until it arrives and the keyboard focus on Load older, says why, and pages on to the imported
    rows, each time from another year naming its year. An import landing after the reader reached its start
    stays out of that start, which says it is the record as read; Refresh history reads it in. Drafts survive,
    and nothing is written from the browser."""
    from datetime import datetime, timedelta, timezone

    from ouroboros import dialogue_store as ds
    client, place, task, _ = scenario(tmp_path, monkeypatch)
    now = datetime.now(timezone.utc)
    for n in range(160):  # a long live conversation, read in stored order until the first import
        ds.append(tmp_path, 'chat', {'ts': (now - timedelta(minutes=300 - n)).isoformat(), 'direction': 'in',
                                     'chat_id': task['chat_id'], 'type': 'place_arrival', 'text': f'Live message {n:03d}',
                                     'source': 'presence:chat', 'sender_label': 'Maya Private', 'sender_session_id': 'maya',
                                     'client_message_id': f'qa-live-{n}', 'task_id': f'qa-live-turn-{n}', 'place_id': place.place_id})
    skill = fixture('extensions_fix_r1.json')['skills'][0]
    skill.update(name='bridge', description='Synthetic connector for captured conversations.', connects=['chat'], install=None)
    evidence = Path(os.environ.get('OUROBOROS_UI_EVIDENCE_DIR', str(tmp_path / 'evidence'))) / 'place-reader-import'
    evidence.mkdir(parents=True, exist_ok=True)
    prefix = f'{engine}-{width}-{theme}'
    browser = getattr(skills_browser, engine).launch(headless=True)
    page = browser.new_page(viewport={'width': width, 'height': 844 if width == 390 else 900}, device_scale_factor=1,
                            locale='en-US', timezone_id='UTC')
    errors, reads = [], []
    page.on('pageerror', lambda error: errors.append(str(error)))
    skills = open_skills(page, extensions=[skill])
    page.route(URL, lambda route: route.fulfill(content_type='text/html; charset=utf-8',
        body=_document().replace('<head>', '<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">')))

    def api(request):
        assert request.method == 'GET', request.url
        url = urlsplit(request.url)
        response = client.get(url.path + ('?' + url.query if url.query else ''))
        if url.path == '/api/chat/history':
            reads.append([response.status_code, response.json().get('reason_code'), 'cursor=' in url.query])
        return response.status_code, response.json()
    for path in ('/api/places', f'/api/places/{place.place_id}/rooms', '/api/chat/history'):
        skills.answers[path] = api
    sheet = page.locator('.place-sheet')
    reader = sheet.locator('.place-convo')
    status = reader.locator('[data-history-status]')

    def settled():
        page.wait_for_function("() => { const s = document.querySelector('.place-convo [data-history-status]');"
                               " return s && !/Reading captured history/.test(s.textContent); }")

    def older_to_start():
        while reader.locator('[data-history-older]').is_visible():
            reader.locator('[data-history-older]').click()
            settled()

    def shown():
        return reader.locator('.place-convo-row').evaluate_all('''rows => rows.map(row => ({
            text: (row.querySelector('.place-convo-text')?.textContent || '').trim(),
            time: row.querySelector('time')?.textContent || '', title: row.querySelector('time')?.title || ''}))''')

    def capture(scene):
        page.screenshot(path=str(evidence / f'{prefix}-{scene}.png'))
    observations = {'synthetic': True, 'engine': engine, 'viewport': [width, 844 if width == 390 else 900], 'theme': theme}
    try:
        page.goto(URL, wait_until='networkidle')
        page.add_script_tag(url='/static/purify.min.js')
        page.add_script_tag(url='/static/marked.min.js')
        page.add_style_tag(url='/static/settings.css')
        page.add_style_tag(url='/static/consciousness.css')
        page.evaluate("({theme,width}) => { document.documentElement.classList.add('ouro-ui'); document.documentElement.dataset.theme=theme; document.documentElement.dataset.layout=width < 720 ? 'stack' : 'docked'; }", {'theme': theme, 'width': width})
        open_place_sheet(page, place.place_id)
        room = sheet.locator('[data-place-room]').first
        room.wait_for()
        sheet.locator('[data-place-act="add-note"]').click()
        sheet.locator('[data-place-draft="note"]').fill('Unsaved private note')
        room.click()
        reader.locator('.place-convo-row').first.wait_for()
        settled()
        before = shown()
        assert reader.locator('[data-history-older]').is_visible() and not any(row['text'].startswith('Earlier') for row in before)
        years = _import_earlier(tmp_path, range(30), 800, 'imp-first')  # the room's first import, while it is open
        reader.locator('[data-history-older]').focus()
        page.keyboard.press('Enter')
        settled()
        assert status.inner_text() == 'Saved history changed, so it was read again from the newest messages.'
        assert reads[-2][:2] == [409, 'history_view_changed'] and reads[-1][0] == 200 and not reads[-1][2], reads
        assert reader.locator('[data-history-older]').evaluate('el => document.activeElement === el'), 'focus stays on Load older'
        assert reader.locator('[data-history-retry]').is_hidden()
        capture('first-import-recovered')
        older_to_start()
        rows = shown()
        texts = [row['text'] for row in rows]
        earlier = [row for row in rows if row['text'].startswith('Earlier message')]
        assert [row['text'] for row in earlier] == [f'Earlier message {n:03d}' for n in range(30)]
        assert texts.index('Earlier message 029') < texts.index('Live message 000') < texts.index('Live message 159')
        assert all(str(years[row['text']]) in row['time'] for row in earlier), earlier[:2]
        # An import shows its send time; its title says when Ouroboros actually saved it (the import's receipt).
        assert all(row['title'].startswith('Sent ') and ' · saved ' in row['title'] for row in earlier), earlier[:2]
        assert str(now.year) not in next(row['time'] for row in rows if row['text'] == 'Live message 159')
        coverage = reader.locator('[data-history-coverage]')
        assert coverage.inner_text().startswith('Start of the record saved when this was read. Refresh history to include anything saved since.')
        reader.locator('.place-convo-row').first.scroll_into_view_if_needed()
        capture('start-with-years')
        _import_earlier(tmp_path, range(100, 105), 1200, 'imp-older')  # lands after the reader reached its start
        assert shown() == rows and 'Earlier message 100' not in reader.inner_text()
        reader.locator('[data-history-refresh]').click()
        settled()
        older_to_start()
        refreshed = [row['text'] for row in shown()]
        assert refreshed[:5] == [f'Earlier message {n:03d}' for n in range(100, 105)] and refreshed[5:] == texts
        reader.locator('.place-convo-row').first.scroll_into_view_if_needed()
        capture('refreshed-start')
        observations['geometry'] = page.evaluate("() => ({width: innerWidth, scrollWidth: document.documentElement.scrollWidth})")
        assert observations['geometry']['scrollWidth'] <= width
        reader.locator('[data-history-back]').click()
        assert sheet.locator('[data-place-draft="note"]').input_value() == 'Unsaved private note'
        assert skills.posts == [], skills.posts
        assert errors == [], errors
    finally:
        observations.update(pageerrors=errors, reads=reads, browser=browser.version)
        (evidence / f'{prefix}.json').write_text(json.dumps(observations, indent=2))
        skills.close(browser)
        client.close()


RETRY_WORDS = 'Ouroboros retried on Standard'


@pytest.mark.parametrize('engine,width,theme', [('chromium', 1280, 'light'), ('webkit', 390, 'dark')])
def test_place_reader_says_a_repeat_on_the_incoming_event_that_opened_the_work_only(skills_browser, tmp_path, monkeypatch, engine, width, theme):
    """A work that ran again on Standard is one quiet fact of the owner's local reading, on the incoming event that
    opened it (the backend's `model_execution.standard_retry`, proved by the event's identity): "Ouroboros retried on
    Standard", never the sender's words and never painted on Ouroboros's own replies, a receipt or another row. It
    survives Refresh history, a cold re-open of the room and a page reload, and a stray flag on an outgoing row paints
    nothing. The producer is the real projection: the work's stored ending marked by `mark_standard_retry`."""
    from ouroboros.task_results import write_task_result
    from ouroboros.task_status import execution_owner_record
    from ouroboros.terminal_projection import mark_standard_retry
    client, place, task, _ = scenario(tmp_path, monkeypatch)
    write_task_result(tmp_path, task['id'], 'completed', metadata=task['metadata'], chat_id=task['chat_id'], task_attempt=0,
                      execution_owner=execution_owner_record(tmp_path, task, 'presence'), model_execution={})
    assert mark_standard_retry(tmp_path, task['id'], 0, repaint=False)['model_execution'] == {'standard_retry': True}
    skill = fixture('extensions_fix_r1.json')['skills'][0]
    skill.update(name='bridge', description='Synthetic connector for captured conversations.', connects=['chat'], install=None)
    evidence = Path(os.environ.get('OUROBOROS_UI_EVIDENCE_DIR', str(tmp_path / 'evidence'))) / 'place-retry'
    evidence.mkdir(parents=True, exist_ok=True)
    prefix = f'{engine}-{width}-{theme}'
    browser = getattr(skills_browser, engine).launch(headless=True)
    page = browser.new_page(viewport={'width': width, 'height': 844 if width == 390 else 900}, device_scale_factor=1,
                            locale='en-US', timezone_id='UTC')
    errors, served, stray = [], [], {'outgoing': False}
    page.on('pageerror', lambda error: errors.append(str(error)))
    skills = open_skills(page, extensions=[skill])
    page.route(URL, lambda route: route.fulfill(content_type='text/html; charset=utf-8',
        body=_document().replace('<head>', '<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">')))

    def api(request):
        assert request.method == 'GET', request.url
        url = urlsplit(request.url)
        response = client.get(url.path + ('?' + url.query if url.query else ''))
        body = response.json()
        if url.path == '/api/chat/history':
            if stray['outgoing']:  # not the contract: the page must not paint an outgoing row from it
                body = {**body, 'messages': [{**m, 'model_execution': {'standard_retry': True}} if m.get('role') != 'user' else m
                                             for m in body.get('messages', [])]}
            # exactly the rows the browser received
            served.append([{'role': m.get('role'), 'text': m.get('content') or m.get('text'), 'execution': m.get('model_execution'),
                            'shown': not m.get('is_progress') and m.get('role') != 'system'}  # the sheet draws no progress or evidence row
                           for m in body.get('messages', [])])
        return response.status_code, body
    for path in ('/api/places', f'/api/places/{place.place_id}/rooms', '/api/chat/history'):
        skills.answers[path] = api
    sheet = page.locator('.place-sheet')
    reader = sheet.locator('.place-convo')

    def decorate():  # once per document: the harness's page carries its scripts, styles and theme only as injected here
        page.add_script_tag(url='/static/purify.min.js')
        page.add_script_tag(url='/static/marked.min.js')
        page.add_style_tag(url='/static/settings.css')
        page.add_style_tag(url='/static/consciousness.css')
        page.evaluate("({theme,width}) => { document.documentElement.classList.add('ouro-ui'); document.documentElement.dataset.theme=theme; document.documentElement.dataset.layout=width < 720 ? 'stack' : 'docked'; }", {'theme': theme, 'width': width})

    def open_room():
        open_place_sheet(page, place.place_id)
        sheet.locator('[data-place-room]').first.click()
        reader.locator('.place-convo-row').first.wait_for()
        settled()

    def settled():
        page.wait_for_function("() => { const s = document.querySelector('.place-convo [data-history-status]');"
                               " return s && !/Reading captured history/.test(s.textContent); }")

    def facts():
        return reader.locator('.place-convo-row').evaluate_all('''rows => rows.map(row => ({
            voice: [...row.classList].find(name => name.startsWith('is-')), who: row.querySelector('.place-convo-who')?.textContent || '',
            text: (row.querySelector('.place-convo-text')?.textContent || '').trim(),
            facts: [...row.querySelectorAll('.place-convo-meta .place-convo-fact')].map(node => node.textContent.trim()),
            authored: [...row.querySelectorAll('.place-convo-meta .place-convo-fact')].filter(node => node.hasAttribute('data-i18n-authored')).length}))''')

    def only_the_opening_event():
        rows = facts()
        said = [row for row in rows if RETRY_WORDS in row['facts']]
        assert len(said) == 1 and sum(row['facts'].count(RETRY_WORDS) for row in rows) == 1, rows
        assert (said[0]['voice'], said[0]['who'], said[0]['text']) == ('is-participant', 'Maya Private', 'Please check **frame 6**.'), said
        assert said[0]['authored'] == 0 and RETRY_WORDS not in said[0]['text'], said  # the host's reading, not the sender's words
        assert 'Focus started' in said[0]['facts'], said  # beside the attention fact of the same event
        assert not any(RETRY_WORDS in row['facts'] for row in rows if row['voice'] in ('is-assistant', 'is-system')), rows
        return rows

    def capture(scene):
        page.screenshot(path=str(evidence / f'{prefix}-{scene}.png'))
    observations = {'synthetic': True, 'engine': engine, 'viewport': [width, 844 if width == 390 else 900], 'theme': theme}
    try:
        page.goto(URL, wait_until='networkidle')
        decorate()
        open_room()
        rows = only_the_opening_event()
        # The real projection named exactly one row the sheet draws, the incoming event, and no reply of Ouroboros: the rows
        # as received (the work's hidden progress and evidence rows carry its ending too; the sheet draws neither).
        named = [(m['role'], m['text']) for m in served[-1] if m['shown'] and m['execution'] == {'standard_retry': True}]
        assert named == [('user', 'Please check **frame 6**.')], served[-1]
        assert any(row['voice'] == 'is-assistant' for row in rows), 'Ouroboros replies are in the room and carry none of it'
        capture('opening-event')
        observations['geometry'] = page.evaluate("() => ({width: innerWidth, scrollWidth: document.documentElement.scrollWidth})")
        assert observations['geometry']['scrollWidth'] <= width
        fact = reader.locator('.place-convo-fact', has_text=RETRY_WORDS)
        box, shell = fact.bounding_box(), sheet.bounding_box()
        assert box['x'] >= shell['x'] and box['x'] + box['width'] <= shell['x'] + shell['width'] + 1, (box, shell)
        # Refresh history re-reads the room: still one fact on the same row, even when an outgoing row carries the field.
        stray['outgoing'] = True
        reader.locator('[data-history-refresh]').click()
        settled()
        assert any(m['shown'] and m['role'] == 'assistant' and m['execution'] == {'standard_retry': True} for m in served[-1]), 'the stray flag reached the page'
        only_the_opening_event()
        capture('refreshed-with-a-stray-outgoing-flag')
        stray['outgoing'] = False
        reader.locator('[data-history-refresh]').click()
        settled()
        only_the_opening_event()
        # A cold re-open of the room, then a real page reload.
        reader.locator('[data-history-back]').click()
        sheet.locator('[data-place-room]').first.click()
        reader.locator('.place-convo-row').first.wait_for()
        settled()
        only_the_opening_event()
        page.reload(wait_until='networkidle')
        decorate()
        open_room()
        only_the_opening_event()
        capture('after-reload')
        assert skills.posts == [], skills.posts
        assert errors == [], errors
    finally:
        observations.update(pageerrors=errors, browser=browser.version)
        (evidence / f'{prefix}.json').write_text(json.dumps(observations, indent=2))
        skills.close(browser)
        client.close()


# The places listing's rows as Circles draws them, inside that page's own wrappers (circles.js initCircles: the body is
# the container its narrow layout reads); each row's state words, tone and overflow by its place id.
CIRCLE_ROWS = """async () => {
    const [{readPlaces}, {unassignedFoldHtml}] = await Promise.all([import('/static/modules/consciousness_api.js'),
        import('/static/modules/circles.js')]);
    const view = await readPlaces(), host = document.createElement('div');
    host.id = 'qa-circles';
    host.innerHTML = `<div class="dashboard-shell"><div class="dashboard-body circles-body" data-circles-body><section
        class="ui-card circles-directory" aria-label="Circles">${unassignedFoldHtml(view.places, {}, {}, {alone: true})}</section></div></div>`;
    document.body.append(host);
    const rows = Object.fromEntries([...host.querySelectorAll('[data-place-open]')].map((row) => {
        const status = row.querySelector('.ui-status'), facts = row.querySelector('.consciousness-place-facts');
        return [row.dataset.placeOpen, {state: status.textContent, tone: status.dataset.tone, label: row.getAttribute('aria-label'),
            cut: facts.scrollWidth - facts.clientWidth, over: row.scrollWidth - row.clientWidth, right: row.getBoundingClientRect().right}];
    }));
    return {rows, wide: document.documentElement.scrollWidth - innerWidth};
}"""


@pytest.mark.parametrize('engine,width,theme', MATRIX)
def test_place_reader_shows_reactions_and_changes_as_labelled_facts(skills_browser, tmp_path, monkeypatch, engine, width, theme):
    """Real producer rows through the real history API: a person's, a chat's, an aggregate's reaction and my own
    receipt read as wordless facts at both widths, with nothing typed as a person's or my speech; words a receipt
    sent beside its reaction stay my speech, followed by its fact. Changes and content without words read the same
    way: a change's revised words stay speech beside it, an author nobody recorded is said so, and my v0 reply never
    takes the facts of the event it answered. A place with no wake kind checked says that setting on its Circles row,
    once in its sheet (under "What calls it here") and on the conversation's state card."""
    from dataclasses import replace
    from ouroboros import places
    from ouroboros.place_intake import decide_attention, reaction_refusal, settle_heard
    from ouroboros.presence_admission import admit_presence_turn
    from ouroboros.presence_delivery import PresenceDeliveryRecorder
    from ouroboros.presence_runner import _log_dialogue, capture_presence_event
    client, place, _task, event = scenario(tmp_path, monkeypatch)
    admission = admit_presence_turn(drive_root=tmp_path, authenticated_transport_skill='bridge',
                                    provider='chat', account_id='qa', conversation_id='design')
    long_excerpt = 'A very long retained target sentence ' * 13
    target = {'message_id': '1712.0001', 'resolution': 'resolved',
              'author': {'display_name': 'Maya Private'}, 'excerpt': {'text': long_excerpt.strip()[:500], 'truncated': True}}
    thumb = {'type': 'name', 'value': 'thumbsup'}
    for key, actor, fact in (
        ('person', {'kind': 'user', 'platform_actor_id': 'ann', 'display_name': 'Ann Reader'},
         {'change': 'add', 'new': [thumb], 'target': target}),
        ('chat', {'kind': 'chat', 'platform_actor_id': '-100', 'display_name': 'News channel', 'authenticated': False},
         {'change': 'replace', 'old': [thumb], 'new': [{'type': 'emoji', 'value': '🤣'}],
          'target': {'message_id': '1712.0002', 'resolution': 'unresolved'}}),
        ('aggregate', {'kind': 'anonymous', 'authenticated': False},
         {'change': 'count', 'counts': [{'type': 'emoji', 'value': '🤣', 'count': 4}],
          'target': {'message_id': '1712.0002', 'resolution': 'unresolved'}}),
    ):
        reaction = replace(event, source_event_id=f'qa-reaction-{key}', actor=actor, text='', facts=(),
                           message={'reaction': {'schema_version': 1, **fact}})
        assert not reaction_refusal({'message': reaction.message, 'actor': actor, 'text': '', 'thread_id': ''})
        decision, details = decide_attention(tmp_path, admission, reaction)
        assert decision == 'silent' and details['reason'] == 'reaction_context_only'
        settle_heard(tmp_path, capture_presence_event(admission, reaction, drive_root=tmp_path), reaction, details['reason'])
    PresenceDeliveryRecorder(tmp_path).record('bridge', {
        'schema_version': 1, 'delivery_id': 'qa-reaction-mine', 'part_id': 'status', 'state': 'delivered', 'provider': 'chat',
        'account_id': 'qa', 'conversation_id': 'design', 'thread_id': '', 'text': '', 'format': '', 'origin': {'kind': 'tool'},
        'message': {'kind': 'operation', 'reaction': {'schema_version': 1, 'operation': 'set', 'new': [thumb],
                    'target': {'message_id': '1712.0001', 'resolution': 'resolved'}, 'effect': 'applied'}}})
    PresenceDeliveryRecorder(tmp_path).record('bridge', {
        'schema_version': 1, 'delivery_id': 'qa-reaction-words', 'part_id': '0', 'state': 'delivered', 'provider': 'chat',
        'account_id': 'qa', 'conversation_id': 'design', 'thread_id': '', 'text': 'Noted, **thanks**.', 'format': '',
        'origin': {'kind': 'tool'}, 'message': {'reaction': {'schema_version': 1, 'operation': 'add', 'new': [thumb],
                    'target': {'message_id': '1712.0002', 'resolution': 'resolved'}, 'effect': 'applied'}}})
    # A named actor's review request and edit (its words as they now stand), an assignment whose initiator the
    # connector could not name, a poll; and my v0 reply to the request, whose transport keeps the event it answered.
    ann = {'platform_actor_id': 'ann', 'display_name': 'Ann Reader'}
    def change(description):
        return {'non_text': [{'kind': 'state_change', 'description': description}]}
    for key, actor, text, message in (
        ('review', ann, '', change('requested a review from qa-bot')),
        ('assigned', {'attribution': 'unknown'}, '', change('assigned qa-bot; the event names no one who did it')),
        ('edited', ann, 'Frame 6 needs more contrast. Steps and a screenshot are in the description.', change('edited the description')),
        ('poll', ann, '', {'non_text': [{'kind': 'poll', 'description': 'poll "Which fix first?": the button; the label'}]})):
        arrival = replace(event, source_event_id=f'qa-{key}', actor=actor, text=text, facts=(), message=message)
        decision, details = decide_attention(tmp_path, admission, arrival)
        assert decision == 'silent' and details['reason'] == ('change_actor_unknown' if key == 'assigned' else 'no_wake_match')
        captured = capture_presence_event(admission, arrival, drive_root=tmp_path)
        settle_heard(tmp_path, captured, arrival, details['reason'])
        if key == 'review':
            _log_dialogue(tmp_path, task=captured, event=arrival, direction='out', text='I will look at the review.',
                          chat_id=captured['chat_id'], user_id=0, task_id=captured['id'])
    # Active with no wake kind checked; the other place of this connector is Active and called by mentions.
    places.edit_place(tmp_path, place.place_id, 'set_wakes', author='owner', wakes=[])
    places.edit_place(tmp_path, place.place_id, 'set_state', author='owner', state='active')
    called = next(row for row in places.place_rows(tmp_path).values() if row.place_id != place.place_id)
    places.edit_place(tmp_path, called.place_id, 'set_wakes', author='owner', wakes=['mention'])
    places.edit_place(tmp_path, called.place_id, 'set_state', author='owner', state='active')
    quiet, held = (places.connect_place(tmp_path, connector='bridge', provider='chat', account_id='qa', conversation_id=room,
                                        label=f'Synthetic {room} room') for room in ('quiet', 'held'))
    places.edit_place(tmp_path, quiet.place_id, 'set_state', author='owner', state='silent')
    places.edit_place(tmp_path, held.place_id, 'set_state', author='owner', state='paused')  # Paused says its own words
    skill = fixture('extensions_fix_r1.json')['skills'][0]
    skill.update(name='bridge', description='Synthetic connector for captured conversations.', connects=['chat'], install=None)
    evidence = Path(os.environ.get('OUROBOROS_UI_EVIDENCE_DIR', str(tmp_path / 'evidence'))) / 'place-reader-reactions'
    evidence.mkdir(parents=True, exist_ok=True)
    browser = getattr(skills_browser, engine).launch(headless=True)
    page = browser.new_page(viewport={'width': width, 'height': 844 if width == 390 else 900}, device_scale_factor=1)
    errors = []
    page.on('pageerror', lambda error: errors.append(str(error)))
    skills = open_skills(page, extensions=[skill])
    page.route(URL, lambda route: route.fulfill(content_type='text/html; charset=utf-8',
        body=_document().replace('<head>', '<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">')))
    def api(request):
        assert request.method == 'GET', request.url
        url = urlsplit(request.url)
        response = client.get(url.path + ('?' + url.query if url.query else ''))
        return response.status_code, response.json()
    for path in ('/api/places', f'/api/places/{place.place_id}/rooms', '/api/chat/history'):
        skills.answers[path] = api
    try:
        page.goto(URL, wait_until='networkidle')
        page.add_script_tag(url='/static/purify.min.js')
        page.add_script_tag(url='/static/marked.min.js')
        page.add_style_tag(url='/static/settings.css')
        page.add_style_tag(url='/static/consciousness.css')
        page.evaluate("({theme,width}) => { document.documentElement.classList.add('ouro-ui'); document.documentElement.dataset.theme=theme; "
                      "document.documentElement.dataset.layout=width < 720 ? 'stacked' : 'wide'; }", {'theme': theme, 'width': width})
        # Circles' rows, as that page draws them from the real places listing: the setting beside the state, muted.
        circles = page.evaluate(CIRCLE_ROWS)
        rows = circles['rows']
        assert rows[place.place_id]['state'] == 'active · no wake kinds checked' and rows[place.place_id]['tone'] == 'muted', rows
        assert 'active · no wake kinds checked' in rows[place.place_id]['label'], rows
        assert rows[called.place_id]['state'] == 'active' and rows[called.place_id]['tone'] == 'ok', rows
        assert rows[quiet.place_id]['state'] == 'silent · no wake kinds checked' and rows[quiet.place_id]['tone'] == 'muted', rows
        assert rows[held.place_id]['state'] == 'paused' and rows[held.place_id]['tone'] == 'muted', rows
        assert all(row['cut'] <= 0 and row['over'] <= 0 and row['right'] <= width + 0.5 for row in rows.values()), rows
        assert circles['wide'] <= 0, circles
        page.screenshot(path=str(evidence / f'{engine}-{width}-{theme}-circles.png'))
        page.evaluate("document.getElementById('qa-circles').remove()")
        open_place_sheet(page, place.place_id)
        sheet = page.locator('.place-sheet')
        sheet.locator('[data-place-room]').first.wait_for()
        # The setting is said once, under "What calls it here", promising neither a wake nor silence.
        assert sheet.locator('.place-state-note').inner_text() == 'Lives here: listens, speaks and acts.'
        wakes = sheet.locator('[data-place-section="wakes"]')
        said = wakes.inner_text()
        assert said.count('kind is checked') == 1 and ('No kind is checked: no event starts a new conversation here at '
                                                       'once. An ongoing conversation can still wake it.') in said, said
        assert 'these still wake it' not in said and 'nothing here wakes it' not in said, said
        assert wakes.locator('input[type="checkbox"]:checked').count() == 0
        sheet.locator('[data-place-room]').first.click()
        reactions = sheet.locator('.place-convo-row:has(.place-convo-reaction)')
        reactions.first.wait_for()
        assert reactions.count() == 5
        rows = reactions.evaluate_all("""nodes => nodes.map(row => ({who: row.querySelector('.place-convo-who').textContent,
            words: row.querySelector('.place-convo-reaction').textContent, facts: row.querySelector('.place-convo-meta').textContent,
            speech: row.querySelectorAll('.place-convo-text').length, voice: row.className,
            said: row.querySelector('.place-convo-text strong')?.textContent || '',
            order: [...row.children].map(node => ['place-convo-meta', 'place-convo-text', 'place-convo-reaction']
                .find(name => node.classList.contains(name)) || node.className)}))""")
        assert [row['who'] for row in rows] == ['Ann Reader', 'News channel', 'Anonymous reactions', 'Ouroboros', 'Ouroboros']
        assert rows[0]['words'].startswith('Reaction: added thumbsup on message 1712.0001 from Maya Private: "')
        assert rows[0]['words'].endswith('(excerpt, truncated)')
        assert rows[1]['words'] == 'Reaction: changed thumbsup to 🤣 on message 1712.0002; its conversation is not resolved'
        assert rows[2]['words'] == 'Reaction: counts observed: 🤣 4 on message 1712.0002; its conversation is not resolved'
        assert rows[3]['words'] == 'Reaction: set reaction thumbsup, requested on message 1712.0001'
        assert all(row['speech'] == 0 for row in rows[:4]) and all('Heard as context' in row['facts'] for row in rows[:3])
        assert 'Delivered' in rows[3]['facts'] and 'is-assistant' in rows[3]['voice']
        assert rows[4]['words'] == 'Reaction: added reaction thumbsup, requested on message 1712.0002'
        assert (rows[4]['speech'], rows[4]['said'], 'is-assistant' in rows[4]['voice']) == (1, 'thanks', True)
        assert rows[4]['order'] == ['place-convo-meta', 'place-convo-text', 'place-convo-reaction']  # words, then the act
        assert not any('is-owner' in row['voice'] for row in rows)
        reactions.first.scroll_into_view_if_needed()
        page.screenshot(path=str(evidence / f'{engine}-{width}-{theme}.png'))
        assert sheet.locator('[data-history-state]').inner_text() == (
            'Active now, no wake kinds checked: it hears, speaks and acts here; an ongoing conversation can still wake it.')
        changes = sheet.locator('.place-convo-row:has(.place-convo-nontext)').evaluate_all("""nodes => nodes.map(row => ({
            who: row.querySelector('.place-convo-who').textContent, authored: row.querySelector('.place-convo-who').hasAttribute('data-i18n-authored'),
            meta: row.querySelector('.place-convo-meta').textContent, speech: row.querySelectorAll('.place-convo-text').length,
            facts: [...row.querySelectorAll('.place-convo-nontext')].map(n => n.textContent.replace(/\\s+/g, ' ').trim()),
            sizes: [...row.querySelectorAll('.place-convo-nontext')].map(n => getComputedStyle(n).fontSize)}))""")
        assert [row['facts'] for row in changes] == [
            ['Change: requested a review from qa-bot'], ['Change: assigned qa-bot; the event names no one who did it'],
            ['Change: edited the description'], ['Without words: poll "Which fix first?": the button; the label']], changes
        assert [row['speech'] for row in changes] == [0, 0, 1, 0], 'no empty bubble; revised words stay speech'
        assert (changes[0]['who'], changes[0]['authored']) == ('Ann Reader', True), changes[0]
        assert (changes[1]['who'], changes[1]['authored']) == ('Author not recorded', False), changes[1]
        assert 'Heard as background; who made this change is unknown' in changes[1]['meta'], changes[1]
        assert all(size == '12px' for row in changes for size in row['sizes']), changes
        reply = sheet.locator('.place-convo-row.is-assistant', has_text='I will look at the review.')
        assert reply.count() == 1 and reply.locator('.place-convo-nontext, .place-convo-reaction').count() == 0, \
            'my v0 reply keeps its words alone, never the facts of the event it answered'
        sheet.locator('.place-convo-row:has(.place-convo-nontext)').first.scroll_into_view_if_needed()
        page.screenshot(path=str(evidence / f'{engine}-{width}-{theme}-changes.png'))
        geometry = sheet.evaluate("""el => { const body = el.querySelector('[data-place-body]');
            return {page: document.documentElement.scrollWidth, width: innerWidth, body: [body.clientWidth, body.scrollWidth],
                    fits: [...el.querySelectorAll('.place-convo-reaction, .place-convo-nontext')].every(n => n.getBoundingClientRect().right <= body.getBoundingClientRect().right + 1)}; }""")
        assert geometry['page'] <= geometry['width'] and geometry['body'][1] <= geometry['body'][0] + 1 and geometry['fits'], geometry
        assert not errors, errors
    finally:
        browser.close()
