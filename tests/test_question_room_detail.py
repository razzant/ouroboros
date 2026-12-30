"""The real one-question read of a task (``?quiz_id=``) feeds the shared browser question reader."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros.gateway.tasks import api_task_get
from ouroboros.owner_quiz import record_asked, record_publication
from ouroboros.projects_registry import bind_task_to_project, create_project
from ouroboros.task_results import write_task_result
from tests.test_secret_hitl import (  # noqa: F401  (the env fixture)
    CANARY,
    TASK,
    _ask,
    _grants,
    _review_clean,
    _save_allow,
    env,
)


def question_world(root):
    a, b = (create_project(root, name, name=name) for name in ('context-a', 'near-b'))
    rows = {'context-main': {'chat_id': 1, 'project_id': a['id']},
            'hidden-main': {'chat_id': 0}, 'plain-main': {'chat_id': 1},
            'project-local': {'chat_id': a['chat_id'], 'project_id': a['id']},
            'converted': {'chat_id': 1, 'project_id': a['id'], 'parent_task_id': 'mid', 'root_task_id': 'root'},
            'unpublished-hidden': {'chat_id': 0}, 'missing-address': {},
            'missing-parent': {'chat_id': 1, 'parent_task_id': 'absent'},
            'foreign': {'chat_id': 17}}
    for tid in ('root', 'mid'):
        write_task_result(root, tid, 'completed', chat_id=1, parent_task_id='root' if tid == 'mid' else '')
    bind_task_to_project(root, 'root', a['id'], origin={'absent': 'system'})
    bind_task_to_project(root, 'mid', b['id'], origin={'absent': 'system'})
    for tid, fields in rows.items():
        write_task_result(root, tid, 'completed', result='Retained question', **fields)
        record_asked(root, tid, quiz_id='q', question='Which source?', options=['Notes', 'Replication'])
        if tid not in {'unpublished-hidden', 'missing-address', 'missing-parent'}:
            record_publication(root, tid, 'q', a['chat_id'] if tid == 'project-local' else 1)
    return a, b


def detail_client(root):
    app = Starlette(routes=[Route('/api/tasks/{task_id}', api_task_get)])
    app.state.drive_root = root
    return TestClient(app)


@pytest.mark.parametrize('task_id', ['context-main', 'hidden-main', 'missing-parent'])
def test_actual_task_detail_recovers_shared_question_form(tmp_path, task_id):
    a, b = question_world(tmp_path)
    detail = detail_client(tmp_path).get(f'/api/tasks/{task_id}?quiz_id=q').json()
    project = b['id'] if task_id == 'converted' else a['id'] if task_id == 'project-local' else ''
    run = subprocess.run([shutil.which('node'), 'web/tests/question_room_detail_consumer.mjs'],
                         input=json.dumps({'detail': detail, 'project': project}), text=True,
                         capture_output=True, timeout=15, cwd=Path(__file__).resolve().parents[1])
    assert run.returncode == 0, run.stdout + run.stderr
    if task_id != 'missing-parent':
        assert detail['owner_quiz']['q']['publication_chat_id'] == (a['chat_id'] if task_id == 'project-local' else 1)


@pytest.mark.parametrize('task_id', ['unpublished-hidden', 'missing-address', 'foreign'])
def test_unknown_or_foreign_detail_cannot_authorize_main(tmp_path, task_id):
    question_world(tmp_path)
    detail = detail_client(tmp_path).get(f'/api/tasks/{task_id}?quiz_id=q').json()
    run = subprocess.run([shutil.which('node'), 'web/tests/question_room_detail_consumer.mjs'],
                         input=json.dumps({'detail': detail, 'project': '', 'refuse': True}), text=True,
                         capture_output=True, timeout=15, cwd=Path(__file__).resolve().parents[1])
    assert run.returncode == 0, run.stdout + run.stderr


def test_unreadable_room_authority_can_recover_within_same_epoch(tmp_path):
    from tests._bindings import break_bindings, heal_bindings
    question_world(tmp_path)
    break_bindings(tmp_path)
    unknown = detail_client(tmp_path).get('/api/tasks/context-main?quiz_id=q').json()
    heal_bindings(tmp_path)
    known = detail_client(tmp_path).get('/api/tasks/context-main?quiz_id=q').json()
    run = subprocess.run([shutil.which('node'), 'web/tests/question_room_detail_consumer.mjs'],
                         input=json.dumps({'detail': known, 'unknown': unknown, 'project': ''}), text=True,
                         capture_output=True, timeout=15, cwd=Path(__file__).resolve().parents[1])
    assert run.returncode == 0, run.stdout + run.stderr


def test_the_detail_names_each_current_questions_own_card_once_its_room_is_known(tmp_path):
    """A question opened through its detail (a counter, a copy that names no row yet, a Project opened at it) quotes
    its own card: the one row in the chat its proven publication fixed, whatever room shows it now; for a current
    question published before cards were named, the asker's rows. Two different rows, a card only in another room, an
    unproven publication or a settled legacy question name none; the address never decides the room."""
    from ouroboros import dialogue_store as ds
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.owner_quiz import _mutate_projection, record_answered

    project = create_project(tmp_path, 'survey', name='Survey notes')
    room = project['chat_id']
    write_task_result(tmp_path, 'asker', 'running', chat_id=1)
    bind_task_to_project(tmp_path, 'asker', project['id'], origin={'absent': 'system'})  # moved from Main after asking

    def card(quiz_id, chat_id, at, named=True):
        row = ds.append(tmp_path, 'chat', {'chat_id': chat_id, 'ts': f'2026-11-30T09:00:0{at}+00:00', 'direction': 'out',
                                           'type': 'quiz', 'task_id': 'asker', 'text': 'Which source?',
                                           'quiz': {'quiz_id': quiz_id, 'state': 'open'},
                                           **({'client_message_id': f'quiz_publication:asker:{quiz_id}'} if named else {})})
        return format_address(row_address(row.row))

    for quiz_id, chat_id in (('named', 1), ('legacy', room), ('twice', room), ('elsewhere', room), ('unproven', 1),
                             ('settled', room)):
        record_asked(tmp_path, 'asker', quiz_id=quiz_id, question='Which source?', options=['Notes', 'Replication'])
        if quiz_id != 'unproven':
            record_publication(tmp_path, 'asker', quiz_id, chat_id, evidence='pre_exposure' if quiz_id == 'named' else 'history')
    named, legacy = card('named', 1, 0), card('legacy', room, 1, named=False)
    card('twice', room, 2, named=False), card('twice', room, 3, named=False)
    card('elsewhere', 1, 4), card('unproven', 1, 5), card('settled', room, 6, named=False)
    record_answered(tmp_path, 'asker', quiz_id='settled', option_index=0, request_id='r1')

    def discharged(quizzes):  # the answer delivered: the question no longer current
        quizzes['settled']['delivery'] = {'kind': 'answer', 'state': 'delivered'}
        return True
    _mutate_projection(tmp_path, 'asker', discharged)
    from ouroboros.owner_quiz import quiz_needs_retention, quiz_states
    assert not quiz_needs_retention(quiz_states(tmp_path, 'asker')['settled'])
    client = detail_client(tmp_path)
    rooms = client.get('/api/tasks/asker').json()['question_rooms']
    assert {quiz: entry.get('row_address') for quiz, entry in rooms.items()} == {
        'named': named, 'legacy': legacy, 'twice': None, 'elsewhere': None, 'unproven': None, 'settled': None}
    assert all(entry['state'] == 'known' and entry['chat_id'] == room for entry in rooms.values())
    for quiz, entry in rooms.items():
        assert client.get(f'/api/tasks/asker?quiz_id={quiz}').json()['question_rooms'] == {quiz: entry}


@pytest.mark.parametrize('damage', ['epoch', 'table'])
def test_a_lost_binding_store_cannot_move_a_question_back_to_main(tmp_path, damage):
    from ouroboros import store, store_bindings

    _, project = question_world(tmp_path)
    client = detail_client(tmp_path)
    path = '/api/tasks/converted?quiz_id=q'
    assert client.get(path).json()['question_rooms']['q']['project_id'] == project['id']
    with store.open_store(tmp_path, write=True) as txn:
        if damage == 'epoch':
            txn.conn.execute('DELETE FROM meta WHERE key=?', (store_bindings.EPOCH,))
        else:
            txn.conn.execute('DROP TABLE task_bindings')
    with store.open_store(tmp_path, write=False) as txn, pytest.raises(store.StoreMigrating):
        store_bindings.slim_rows_in(txn, ['mid'])
    for tid in ('mid', 'plain-main'):
        assert store_bindings.observe_result_project(tmp_path, tid) == ('', 'StoreMigrating')
    detail = client.get(path)
    assert detail.status_code == 200 and detail.json()['question_rooms']['q'] == {'state': 'unknown'}


def test_one_question_checks_only_its_room_in_the_captured_ancestry(tmp_path, monkeypatch):
    from ouroboros import project_admission, projects_registry, store_bindings

    a, b = question_world(tmp_path)
    registry = projects_registry._registry_path(tmp_path)
    data = json.loads(registry.read_text(encoding="utf-8"))
    next(p for p in data["projects"] if p["id"] == a["id"])["lifecycle"] = False
    registry.write_text(json.dumps(data), encoding="utf-8")
    captured, registries = [], []
    read = store_bindings.slim_rows_in
    snapshot = project_admission._registry_snapshot

    def selected(txn, ids):
        captured.append(set(ids))
        return read(txn, captured[-1])

    def counted(*args, **kwargs):
        registries.append(1)
        return snapshot(*args, **kwargs)

    monkeypatch.setattr(store_bindings, "slim_rows_in", selected)
    monkeypatch.setattr(store_bindings, "projection", lambda *a, **k: pytest.fail("read all bindings"))
    monkeypatch.setattr(project_admission, "_registry_snapshot", counted)
    client = detail_client(tmp_path)
    moved = client.get("/api/tasks/converted?quiz_id=q")
    assert moved.status_code == 200 and moved.json()["question_rooms"]["q"] == {
        "state": "known", "chat_id": b["chat_id"], "project_id": b["id"]}
    assert captured == [{"converted", "mid", "root"}] and registries == [1]
    damaged = client.get("/api/tasks/project-local?quiz_id=q")
    assert damaged.status_code == 200 and damaged.json()["question_rooms"]["q"] == {"state": "unknown"}
    assert captured[-1] == {"project-local"} and len(registries) == 2


def _edit_registry(root, change):
    from ouroboros import projects_registry

    path = projects_registry._registry_path(root)
    data = json.loads(path.read_text(encoding='utf-8'))
    change(data['projects'])
    path.write_text(json.dumps(data), encoding='utf-8')


def _count_registry_reads(monkeypatch):
    from ouroboros import project_admission

    reads, snapshot = [], project_admission._registry_snapshot

    def counted(*args, **kwargs):
        reads.append(1)
        return snapshot(*args, **kwargs)

    monkeypatch.setattr(project_admission, '_registry_snapshot', counted)
    return reads


def _contact(task_id):
    return {'task_id': task_id, 'binding_id': 'place', 'source_event_id': 'event'}


def test_a_retrys_own_questions_take_the_retrys_room_contact_and_card(tmp_path, monkeypatch):
    """A detail asked by an interrupted attempt's id answers with the physical retry and its questions. Their Project,
    private contact and card go by the retry's id; the one-question read keeps the exact id it was asked by."""
    from ouroboros import dialogue_import, task_results, task_store
    from ouroboros import dialogue_store as ds
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.task_status import load_effective_task_result

    project = create_project(tmp_path, 'survey', name='Survey notes')
    write_task_result(tmp_path, 'first', 'interrupted', chat_id=1, superseded_by='retry', retry_task_id='retry')
    write_task_result(tmp_path, 'retry', 'completed', result='Retained question', chat_id=1)
    bind_task_to_project(tmp_path, 'retry', project['id'], origin={'absent': 'system'})  # moved after the retry began
    for quiz_id, contact in (('q', None), ('private', _contact('retry'))):
        record_asked(tmp_path, 'retry', quiz_id=quiz_id, question='Which source?', options=['Notes'],
                     presence_contact=contact)
        record_publication(tmp_path, 'retry', quiz_id, 1)
    card = ds.append(tmp_path, 'chat', {
        'chat_id': 1, 'ts': '2026-11-30T09:00:00+00:00', 'direction': 'out', 'type': 'quiz', 'task_id': 'retry',
        'text': 'Which source?', 'quiz': {'quiz_id': 'q', 'state': 'open'}, 'client_message_id': 'quiz_publication:retry:q'})
    expected = {
        'q': {'state': 'known', 'chat_id': project['chat_id'], 'project_id': project['id'],
              'row_address': format_address(row_address(card.row))},
        'private': {'state': 'known', 'chat_id': 1, 'project_id': '', 'also_project_ids': [project['id']]}}
    client = detail_client(tmp_path)
    detail = client.get('/api/tasks/first').json()
    assert (detail['task_id'], detail['question_rooms']) == ('retry', expected)

    from ouroboros.gateway.main_decisions import effective_question_rooms

    data = load_effective_task_result(tmp_path, 'first')
    with monkeypatch.context() as patch:
        for module in (task_store, task_results):
            patch.setattr(module, 'read_document', lambda *_a, **_k: pytest.fail('loaded a result again'))
        assert effective_question_rooms(tmp_path, 'first', data, data['owner_quiz']) == expected
        for unproven in (None, '', '../retry', 'first'):  # no id, no valid one, or not the one the retry was read by
            assert effective_question_rooms(tmp_path, 'first', {**data, 'task_id': unproven}, data['owner_quiz']) == {
                'q': {'state': 'unknown'}, 'private': {'state': 'unknown'}}, unproven

    monkeypatch.setattr(dialogue_import, 'coverage', lambda *_args, **_kwargs: {'imported': True})
    assert client.get('/api/tasks/retry?quiz_id=q').json()['question_rooms'] == {'q': expected['q']}
    assert client.get('/api/tasks/first?quiz_id=q').status_code == 404


def test_a_hidden_authors_question_in_main_belongs_to_the_legacy_project_reserving_it(tmp_path, monkeypatch):
    """As history shows it: an ordinary question published in a chat 1 that a Project reserves is that Project's, by
    one registry read however many there are. A private one stays Main's, an unpublished one has no room, and a
    Project whose own routing is damaged is no proof."""
    from ouroboros.gateway.main_decisions import question_display_rooms
    from ouroboros.owner_quiz import quiz_states
    from ouroboros.projects_registry import RoomResolver, reserved_rooms

    question_world(tmp_path)
    for quiz_id, contact in (('second', None), ('unpublished', None), ('private', _contact('hidden-main'))):
        record_asked(tmp_path, 'hidden-main', quiz_id=quiz_id, question='Which source?', options=['Notes'],
                     presence_contact=contact)
        if quiz_id != 'unpublished':
            record_publication(tmp_path, 'hidden-main', quiz_id, 1)
    client, quizzes = detail_client(tmp_path), quiz_states(tmp_path, 'hidden-main')
    main, unknown = {'state': 'known', 'chat_id': 1, 'project_id': ''}, {'state': 'unknown'}
    legacy = {**main, 'project_id': 'legacy'}

    def shown(ordinary):
        return {'q': ordinary, 'second': ordinary, 'unpublished': unknown, 'private': main}

    assert client.get('/api/tasks/hidden-main').json()['question_rooms'] == shown(main), 'nothing reserves Main'
    _edit_registry(tmp_path, lambda projects: projects.append({'id': 'legacy', 'chat_id': 1}))
    assert client.get('/api/tasks/hidden-main').json()['question_rooms'] == shown(legacy)
    assert client.get('/api/tasks/hidden-main?quiz_id=q').json()['question_rooms'] == {'q': legacy}

    reserved = {row['id']: row for row in reserved_rooms(tmp_path)}
    reads = _count_registry_reads(monkeypatch)
    assert question_display_rooms(tmp_path, 'hidden-main', quizzes) == shown(legacy) and reads == [1]
    census = RoomResolver(tmp_path, strict=True, reserved=reserved)
    assert question_display_rooms(tmp_path, 'hidden-main', quizzes, rooms=census, project_ids={
        row['chat_id']: row['id'] for row in reserved.values()}) == shown(legacy)
    hidden = quiz_states(tmp_path, 'unpublished-hidden')
    assert question_display_rooms(tmp_path, 'unpublished-hidden', hidden) == {'q': unknown}
    assert reads == [1], 'neither prepared rooms nor an unpublished question read the registry'

    _edit_registry(tmp_path, lambda projects: projects[-1].update(lifecycle=False))
    for quiz_id, room in (('q', unknown), ('private', main)):
        assert client.get(f'/api/tasks/hidden-main?quiz_id={quiz_id}').json()['question_rooms'] == {quiz_id: room}


def test_rooms_prepared_without_reservations_never_prove_that_main_is_free(tmp_path, monkeypatch):
    """A hidden author's walk needs no registry, so ``for_tasks`` leaves it unread. Lent with or without a chat map,
    such rooms cannot say that nobody reserves Main: the ordinary question published there is unknown, the private one
    keeps Main, and nothing is read to settle it. Reservations read on request, or proved empty, do settle it."""
    from ouroboros.gateway.main_decisions import question_display_rooms
    from ouroboros.owner_quiz import quiz_states
    from ouroboros.projects_registry import RoomResolver, reserved_rooms

    question_world(tmp_path)
    record_asked(tmp_path, 'hidden-main', quiz_id='private', question='Which source?', options=['Notes'],
                 presence_contact=_contact('hidden-main'))
    record_publication(tmp_path, 'hidden-main', 'private', 1)
    _edit_registry(tmp_path, lambda projects: projects.append({'id': 'legacy', 'chat_id': 1}))
    quizzes = quiz_states(tmp_path, 'hidden-main')
    main, unknown = {'state': 'known', 'chat_id': 1, 'project_id': ''}, {'state': 'unknown'}

    def prepared(task_id='hidden-main', **reservations):
        return RoomResolver.for_tasks(tmp_path, [task_id], **reservations)

    asked = prepared(read_reserved=lambda root: {row['id']: row for row in reserved_rooms(root)})
    reads = _count_registry_reads(monkeypatch)
    for rooms, project_ids, ordinary in (
            (prepared(), None, unknown), (prepared(), {}, unknown), (prepared(), {1: 'legacy'}, unknown),
            (asked, None, {**main, 'project_id': 'legacy'}), (asked, {1: 'legacy'}, {**main, 'project_id': 'legacy'}),
            (prepared(reserved={}), None, main), (prepared(reserved={}), {}, main)):
        assert question_display_rooms(tmp_path, 'hidden-main', quizzes, rooms=rooms, project_ids=project_ids) == {
            'q': ordinary, 'private': main}, (rooms.reserved, project_ids)

    monkeypatch.setattr(RoomResolver, 'home_reservations', lambda *_: pytest.fail('asked who reserves Main'))
    hidden = quiz_states(tmp_path, 'unpublished-hidden')
    for rooms in (None, prepared('unpublished-hidden')):
        assert question_display_rooms(tmp_path, 'unpublished-hidden', hidden, rooms=rooms) == {'q': unknown}
    assert reads == [], 'neither lent rooms nor an unpublished question read the registry'


def test_prepared_rooms_place_a_question_without_a_chat_map_and_check_its_route(tmp_path, monkeypatch):
    """Rooms lent without ``project_ids`` answer from their own reservations. Those were admitted by identity alone,
    so with or without the map the chosen Project's routing is checked and a damaged one proves no room."""
    from ouroboros.gateway.main_decisions import question_display_rooms
    from ouroboros.owner_quiz import quiz_states
    from ouroboros.projects_registry import RoomResolver

    a, b = question_world(tmp_path)
    _edit_registry(tmp_path, lambda projects: next(p for p in projects if p['id'] == a['id']).update(lifecycle=False))
    rooms = RoomResolver.for_tasks(tmp_path, ['converted', 'project-local', 'plain-main'])
    assert question_display_rooms(tmp_path, 'converted', quiz_states(tmp_path, 'converted'),
                                  rooms=RoomResolver(tmp_path, strict=True))['q']['project_id'] == b['id']
    reads = _count_registry_reads(monkeypatch)
    for project_ids in (None, {project['chat_id']: project['id'] for project in (a, b)}):
        shown = {task_id: question_display_rooms(tmp_path, task_id, quiz_states(tmp_path, task_id), rooms=rooms,
                                                 project_ids=project_ids)['q']
                 for task_id in ('converted', 'project-local', 'plain-main')}
        assert shown == {'converted': {'state': 'known', 'chat_id': b['chat_id'], 'project_id': b['id']},
                         'project-local': {'state': 'unknown'},
                         'plain-main': {'state': 'known', 'chat_id': 1, 'project_id': ''}}
    assert reads == []


def test_one_question_reads_as_its_task_detail_states_it_without_that_details_work(tmp_path, monkeypatch):
    """``?quiz_id=`` answers exactly the detail's block, room and wait of one question, whatever its room, while nothing
    of the task's effective result, reviews, files or cost is worked out: a slow task detail cannot hold it (#5275).
    A found ordinary question also asks for no secret form's result and no index row."""
    from ouroboros import secret_requests, task_store
    from ouroboros.gateway import tasks

    a, _b = question_world(tmp_path)
    wait = {'wait_id': 'w1', 'quiz_id': 'q', 'state': 'resumed', 'resume_reason': 'timeout'}
    write_task_result(tmp_path, 'went-on', 'running', chat_id=1, result='Partial', owner_wait=wait)
    for quiz_id in ('q', 'other'):
        record_asked(tmp_path, 'went-on', quiz_id=quiz_id, question='Which source?', options=['Notes', 'Replication'])
        record_publication(tmp_path, 'went-on', quiz_id, 1)
    asked = ['context-main', 'hidden-main', 'plain-main', 'project-local', 'converted', 'unpublished-hidden',
             'missing-address', 'missing-parent', 'foreign', 'went-on']
    client = detail_client(tmp_path)
    details = {tid: client.get('/api/tasks/' + tid).json() for tid in asked}
    assert details['project-local']['question_rooms']['q']['project_id'] == a['id']

    def unread(*_args, **_kwargs):
        raise AssertionError('the task detail was worked out for one question')

    for name in ('load_effective_task_result', 'public_task_result', '_plan_objections_view', 'task_artifact_stores',
                 '_task_cost_breakdown_view'):
        monkeypatch.setattr(tasks, name, unread)
    monkeypatch.setattr(secret_requests, 'quiz_history_view', unread)
    monkeypatch.setattr(task_store, 'exists', unread)
    for tid, detail in details.items():
        one = client.get(f'/api/tasks/{tid}?quiz_id=q')
        assert (one.status_code, one.headers['cache-control']) == (200, 'no-store'), tid
        assert one.json() == {'task_id': tid, 'owner_quiz': {'q': detail['owner_quiz']['q']},
                              'question_rooms': {'q': detail['question_rooms']['q']},
                              **({'owner_wait': {'quiz_id': 'q', 'state': 'resumed', 'resume_reason': 'timeout'}}
                                 if tid == 'went-on' else {})}


def test_a_missing_question_is_absent_only_when_its_record_was_read(tmp_path, monkeypatch):
    """404 names a question no record holds; a store that cannot be read, whose history is still importing, or that
    knows the task but has no body of it (lost, or set aside by the import) answers 503 instead, so a card never settles
    or resends on a failed read. No outcome is cached. A miss reads the task's document once, and once more only when
    its history is known to be whole; an empty id names nothing to read."""
    from ouroboros import dialogue_import, store, store_import, task_store
    from ouroboros.store import StoreError, StoreMigrating

    question_world(tmp_path)
    client, stored, documents = detail_client(tmp_path), task_store.read_document, []

    def counted(root, task_id, **kwargs):
        documents.append(task_id)
        return stored(root, task_id, **kwargs)

    def read(address):
        documents.clear()
        response = client.get('/api/tasks/' + address)
        assert response.headers['cache-control'] == 'no-store', address
        return response.status_code, response.json()

    monkeypatch.setattr(task_store, 'read_document', counted)
    monkeypatch.setattr(dialogue_import, 'coverage', lambda *_args, **_kwargs: {'imported': True})
    assert read('context-main?quiz_id=gone') == (404, {'error': 'quiz not found'})
    assert documents == ['context-main'] * 2
    assert read('nobody?quiz_id=q') == (404, {'error': 'task not found'})
    with store.open_store(tmp_path, write=True) as txn:
        txn.conn.execute("DELETE FROM task_bodies WHERE task_id='hidden-main'")  # its index row stands
        txn.set_meta(store_import.OCCUPIED, {'set-aside': 'quarantined_before_import'})  # no row: its file was refused
    for asker in ('hidden-main', 'set-aside'):
        assert read(f'{asker}?quiz_id=q') == (503, {'error': 'the question could not be read'}), asker

    monkeypatch.setattr(dialogue_import, 'coverage', lambda *_args, **_kwargs: {'imported': False})
    assert read('context-main?quiz_id=gone') == (503, {'error': 'the question could not be read'})
    assert documents == ['context-main']
    assert read('context-main?quiz_id=q')[0] == 200, 'a stored question needs no history'

    for failure, body in ((StoreError('damaged'), {'error': 'the question could not be read'}),
                          (StoreMigrating('importing'), {'error': 'the task store is importing; retry shortly',
                                                         'reason_code': 'migrating'})):
        def failing(*_args, failure=failure, **_kwargs):
            raise failure
        monkeypatch.setattr(task_store, 'read_document', failing)
        assert read('context-main?quiz_id=q') == (503, body)
        assert read('context-main?quiz_id=') == (404, {'error': 'quiz not found'}), 'neither the task nor its history is read'


def test_a_question_asked_between_the_two_reads_is_stated_with_the_wait_of_its_own_read(tmp_path, monkeypatch):
    """The read made once the history is known to be whole answers alone: a question that arrived meanwhile never stands
    beside the wait the first read held."""
    from ouroboros import dialogue_import

    write_task_result(tmp_path, 'asker', 'running', chat_id=1,
                      owner_wait={'wait_id': 'w1', 'quiz_id': 'earlier', 'state': 'resumed', 'resume_reason': 'timeout'})

    def asked_meanwhile(*_args, **_kwargs):
        write_task_result(tmp_path, 'asker', 'running', owner_wait={'wait_id': 'w2', 'quiz_id': 'q', 'state': 'waiting'})
        record_asked(tmp_path, 'asker', quiz_id='q', question='Which source?', options=['Notes', 'Replication'])
        record_publication(tmp_path, 'asker', 'q', 1)
        return {'imported': True}

    monkeypatch.setattr(dialogue_import, 'coverage', asked_meanwhile)
    one = detail_client(tmp_path).get('/api/tasks/asker?quiz_id=q')
    assert one.status_code == 200 and one.json()['owner_quiz']['q']['state'] == 'open'
    assert one.json()['owner_wait'] == {'quiz_id': 'q', 'state': 'waiting'}


def test_an_answer_its_projection_let_go_is_read_from_its_history_row(tmp_path):
    """A settled answer can leave the task's bounded projection. The card that still holds an unconfirmed answer to it
    then reads the recorded winner in its own room, so it settles and offers no second send. The row is enough also
    when the task's body is gone."""
    from ouroboros import dialogue_import, store
    from tests._dialogue import seed

    question_world(tmp_path)
    seed(tmp_path, archives={'chat_20261120T000000.jsonl': [
        {'ts': '2026-11-20T00:00:00+00:00', 'direction': 'system', 'type': 'quiz_answer', 'source': 'owner_quiz_answer',
         'chat_id': 1, 'task_id': 'plain-main', 'client_message_id': 'quiz_answer:plain-main:let-go',
         'text': 'The owner answered.',
         'quiz': {'quiz_id': 'let-go', 'state': 'answered', 'request_id': 'web-1', 'answered_index': 0,
                  'comment': 'First', 'delivery': {'kind': 'answer', 'state': 'owed'}}}]})
    client = detail_client(tmp_path)
    assert client.get('/api/tasks/plain-main?quiz_id=let-go').status_code == 503, 'its history is still to import'
    dialogue_import.cutover(tmp_path)
    dialogue_import.run_dialogue_import(tmp_path)
    detail = client.get('/api/tasks/plain-main?quiz_id=let-go').json()
    assert detail['owner_quiz'] == {'let-go': {'quiz_id': 'let-go', 'state': 'answered', 'request_id': 'web-1',
                                               'answered_index': 0, 'comment': 'First'}}, 'its frozen delivery is not today\'s'
    assert detail['question_rooms']['let-go'] == {'state': 'known', 'chat_id': 1, 'project_id': ''}
    with store.open_store(tmp_path, write=True) as txn:
        txn.conn.execute("DELETE FROM task_bodies WHERE task_id='plain-main'")
    bodyless = client.get('/api/tasks/plain-main?quiz_id=let-go')
    assert (bodyless.status_code, bodyless.json()['owner_quiz']) == (200, detail['owner_quiz'])


@pytest.mark.parametrize('failed, owed, rows', [
    ('_change_allow', True, 1), ('_record_late_allow', True, 0), ('', False, 1),
], ids=['card-not-written', 'history-not-written', 'card-let-go'])
def test_an_allow_kept_as_waiting_shows_the_result_learned_since(env, monkeypatch, failed, owed, rows):  # noqa: F811
    """A question's record can keep Save and allow waiting for admission after the grant: the result did not reach its
    card, or the card left the projection and the answer's earlier row remains. The read shows the result that history
    or its receipt holds, as the other readers do; it grants nothing and changes no record."""
    from ouroboros import secret_requests
    from ouroboros.dialogue_store import rows_by_client_id
    from ouroboros.gateway.task_decision import _recorded_quiz
    from ouroboros.owner_quiz import _mutate_projection
    from ouroboros.skill_grant_follow import read_consent_outcomes
    from ouroboros.store import StoreBusy

    def busy(*_args, **_kwargs):
        raise StoreBusy('synthetic write failure')

    def shown():
        one = detail_client(env.root).get(f'/api/tasks/{TASK}?quiz_id={quiz_id}').json()
        return one['owner_quiz'][quiz_id]['secret_outcome']['allow']

    def kept():
        return (_recorded_quiz(env.root, f'quiz:{TASK}:{quiz_id}')[1], _grants(env), read_consent_outcomes(env.root),
                [item.row for item in rows_by_client_id(env.root, f'secret_allow_result:{TASK}:{quiz_id}')])

    # Finish the setup before reading the card: an early save receipt predates the grant step.
    monkeypatch.setattr('ouroboros.skill_lifecycle_queue.JOB_ANSWER_WAIT_SEC', None)
    quiz_id = _ask(env)
    assert _save_allow(env, quiz_id, {'botToken': CANARY}).json()['secret_outcome']['allow']['state'] == 'deferred'
    before = kept()
    assert shown()['state'] == 'deferred' and before[1]['granted_keys'] == [] and kept() == before

    with monkeypatch.context() as patch:
        if failed:
            patch.setattr(secret_requests, failed, busy)
        _review_clean(env)  # the admission this allow waited for: its key is granted now
    if not failed:
        _mutate_projection(env.root, TASK, lambda quizzes: quizzes.pop(quiz_id))  # as the cap lets a settled card go
    record, grants, receipts, history = before = kept()
    assert record['secret_outcome']['allow']['state'] == 'deferred' and grants['granted_keys'] == ['FAKEPLUG_TOKEN']
    assert (bool(receipts), len(history)) == (owed, rows)
    allow = shown()
    assert (allow['state'], allow['granted_keys']) == ('granted', ['FAKEPLUG_TOKEN']) and allow['resolved_at']
    assert kept() == before
