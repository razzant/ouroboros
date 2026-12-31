"""The real one-question read of a task (``?quiz_id=``) feeds the shared browser question reader."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros.gateway.task_decision import rejoin_decision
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


def _rejoin(root, task_id, quiz_id):
    return rejoin_decision(root, {'decision_id': f'quiz:{task_id}:{quiz_id}', 'request_id': 'web-1', 'rejoin': True})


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


def test_the_detail_names_each_current_questions_own_card_once_its_room_is_known(tmp_path, monkeypatch):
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

    from ouroboros import chat_references, dialogue_import
    from ouroboros.store import StoreError
    from tests import _dialogue as dialogue_test

    known = {qid: {key: value for key, value in item.items() if key != 'row_address'} for qid, item in rooms.items()}
    for module, attr, error in ((ds, 'iter_probes', StoreError('dialogue busy')),
                                (chat_references, 'published_question_addresses', OSError('io error'))):
        with monkeypatch.context() as broken:
            broken.setattr(module, attr, lambda *a, **kw: (_ for _ in ()).throw(error))
            with pytest.raises(type(error)):
                chat_references.published_question_addresses(tmp_path, [('asker', 'named', 1)])
            full = client.get('/api/tasks/asker')
            assert full.status_code == 200 and full.json()['question_rooms'] == known
            for qid in ('named', 'legacy'):
                one = client.get(f'/api/tasks/asker?quiz_id={qid}')
                assert one.status_code == 200 and one.json()['owner_quiz'][qid]['quiz_id'] == qid
                assert one.json()['question_rooms'] == {qid: known[qid]}

    dialogue_test.seed(tmp_path, live={'chat': [{
        'ts': '2026-11-30T09:00:07+00:00', 'direction': 'out', 'chat_id': room, 'task_id': 'asker', 'type': 'quiz',
        'text': 'Second copy', 'quiz': {'quiz_id': 'legacy', 'state': 'open'},
    }]})
    monkeypatch.setattr(dialogue_import, 'cutover', lambda *a, **kw: pytest.fail('detail started cutover'))
    assert client.get('/api/tasks/asker?quiz_id=legacy').json()['question_rooms'] == {'legacy': known['legacy']}
    assert client.get('/api/tasks/asker?quiz_id=named').json()['question_rooms'] == {'named': rooms['named']}
    assert client.get('/api/tasks/asker').json()['question_rooms'] == {**known, 'named': rooms['named']}
    assert dialogue_import.legacy_replan_owed(tmp_path)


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
    monkeypatch.setattr(task_store, 'read_document', unread)
    for tid, detail in details.items():
        one = client.get(f'/api/tasks/{tid}?quiz_id=q')
        assert (one.status_code, one.headers['cache-control']) == (200, 'no-store'), tid
        assert one.json() == {'task_id': tid, 'owner_quiz': {'q': detail['owner_quiz']['q']},
                              'question_rooms': {'q': detail['question_rooms']['q']},
                              **({'owner_wait': {'quiz_id': 'q', 'state': 'resumed', 'resume_reason': 'timeout'}}
                                 if tid == 'went-on' else {})}


def test_question_documents_capture_only_the_requested_fields_and_keep_notes_separate(tmp_path, monkeypatch):
    from ouroboros import artifacts, store, store_task_cards, task_store
    from tests._store_shared import seed_result

    quiz = {'q': {'question': 'Какой формат? \0 \udcff 🌍', 'options': [True, False, None, 0, 1.25, 2**70]}}
    wait = {'state': 'waiting', 'quiz_id': 'q', 'wait_id': 'w1'}
    note = artifacts.actor_source_reference(category='context_checkpoints', source_id='working-notes',
                                           data=b'notes', extension='json')
    seed_result(tmp_path, 'asked', {'status': 'running', 'owner_quiz': quiz, 'owner_wait': wait,
                                    'working_notes': note, 'result': 'irrelevant' * 22000})
    seed_result(tmp_path, 'other', {'status': 'completed'})
    with store.open_store(tmp_path, write=True) as txn:
        txn.conn.execute("DELETE FROM tasks WHERE task_id='other'")  # the body survives
    captured, plans, capture = [], [], task_store.capture

    def measured(conn, sql, params, columns):
        plans.append([row[3] for row in conn.execute('EXPLAIN QUERY PLAN ' + sql, params)])
        answer = capture(conn, sql, params, columns)
        captured.append(answer.text)
        return answer

    monkeypatch.setattr(task_store, 'capture', measured)
    documents = task_store.question_documents(tmp_path, iter(['asked', 'other', 'asked', 'unknown']))
    assert documents == {'asked': {'task_id': 'asked', 'status': 'running', 'owner_quiz': quiz, 'owner_wait': wait},
                         'other': {'task_id': 'other', 'status': 'completed', 'owner_quiz': None, 'owner_wait': None}}
    assert documents['asked']['owner_quiz']['q']['options'][0] is True
    print('question capture bytes:', len(captured[0].encode()))
    assert len(captured) == 1 and len(captured[0].encode()) < 1024 and 'irrelevant' not in captured[0]
    assert sum('SEARCH' in step and 'task_id=?' in step for step in plans[0]) == 2, plans
    assert not set(documents['asked']) & {*store.ROW_BACKED_FIELDS, *store_task_cards.FIELDS}
    assert task_store.working_note_documents(tmp_path, ['asked', 'other']) == {
        'asked': {'task_id': 'asked', 'status': 'running', 'working_notes': note}}
    assert len(captured) == 2 and len(captured[1].encode()) < 1024


def test_question_documents_keep_nonfinite_values_and_isolate_bad_bodies(tmp_path, monkeypatch):
    import math
    from ouroboros import store, task_store
    from tests._store_shared import unavailable_store

    ids = ['good', 'wrong', 'nonfinite', 'torn', 'utf8', 'field', 'array', 'lost', 'empty']
    with store.open_store(tmp_path, write=True) as txn:
        for tid in ids:
            txn.store_task({'task_id': tid, 'status': 'running', 'owner_quiz': {'q': {'state': 'open'}}})
        txn.conn.executemany('UPDATE task_bodies SET body=? WHERE task_id=?', [
            ('{"task_id":"other","status":false,"owner_quiz":"broken","owner_wait":[]}', 'wrong'),
            ('{"task_id":"nonfinite","status":"running","cost":-Infinity,"owner_quiz":'
             '{"q":{"quiz_id":"q","state":"open","n":NaN},"other":{"quiz_id":"other","state":"open"}}}', 'nonfinite'),
            ('{', 'torn'), ('[]', 'array'), ('{}', 'empty')])
        txn.conn.execute("UPDATE task_bodies SET body=CAST(X'7B22FF' AS TEXT) WHERE task_id='utf8'")
        # JSON1 can pass this complete object and copy the invalid byte into a projected string.
        bad = b'{"task_id":"field","status":"running","owner_quiz":{"q":{"question":"\xff"}}}'
        txn.conn.execute("UPDATE task_bodies SET body=CAST(? AS TEXT) WHERE task_id='field'", (bad,))
        print('invalid UTF-8 in owner_quiz, json_valid and extracted bytes:', tuple(txn.conn.execute(
            "SELECT json_valid(body), CASE WHEN json_valid(body) THEN hex(json_extract(body, '$.owner_quiz')) END "
            "FROM task_bodies WHERE task_id='field'").fetchone()))
        txn.conn.execute("DELETE FROM task_bodies WHERE task_id='lost'")
    documents = task_store.question_documents(tmp_path, ids)
    assert documents['good']['owner_quiz'] == {'q': {'state': 'open'}}
    assert documents['wrong'] == {'task_id': 'other', 'status': False, 'owner_quiz': 'broken', 'owner_wait': []}
    assert math.isnan(documents['nonfinite']['owner_quiz']['q']['n']) and 'cost' not in documents['nonfinite']
    client = detail_client(tmp_path)
    response = client.get('/api/tasks/nonfinite?quiz_id=q')
    assert (response.status_code, response.headers['cache-control']) == (503, 'no-store')
    assert response.json() == {'error': 'the question could not be read'}
    assert client.get('/api/tasks/nonfinite?quiz_id=other').json()['owner_quiz'] == {
        'other': {'quiz_id': 'other', 'state': 'open'}}
    assert all(documents[tid] == {} for tid in ('torn', 'utf8', 'field', 'array', 'lost', 'empty'))
    assert task_store.working_note_documents(tmp_path, ['empty']) == {
        'empty': {'task_id': None, 'status': None, 'working_notes': None}}
    unavailable_store(monkeypatch)
    assert task_store.question_documents(tmp_path, []) == {}
    with pytest.raises(store.StoreBusy):
        task_store.question_documents(tmp_path, ids)
    with pytest.raises(store.StoreBusy):
        task_store.question_documents(tmp_path)


@pytest.mark.parametrize('cost', [0, float('inf')], ids=['json1', 'raw'])
def test_explicit_null_question_map_is_unreadable_but_omission_is_valid(tmp_path, cost):
    from ouroboros import store, task_store

    with store.open_store(tmp_path, write=True) as txn:
        for tid, fields in [('absent', {}), ('damaged', {'owner_quiz': None})]:
            txn.store_task({'task_id': tid, 'status': 'running', 'cost': cost, **fields})
        txn.conn.execute('UPDATE tasks SET has_owner_questions=NULL')
    expected = {'absent': {'task_id': 'absent', 'status': 'running', 'owner_quiz': None, 'owner_wait': None},
                'damaged': {}}
    assert task_store.question_documents(tmp_path, expected) == task_store.question_documents(tmp_path) == expected
    assert task_store.working_note_documents(tmp_path, ['damaged'])['damaged']['status'] == 'running'
    client = detail_client(tmp_path)
    for tid, code, reason in [('absent', 404, 'request_not_recorded'), ('damaged', 503, 'quiz_answer_unconfirmed')]:
        response = client.get(f'/api/tasks/{tid}?quiz_id=q')
        assert (response.status_code, response.headers['cache-control']) == (code, 'no-store')
        status, receipt = _rejoin(tmp_path, tid, 'q')
        assert (status, receipt['reason_code']) == (code, reason) and 'state' not in receipt


def test_question_members_and_pages_share_one_read_then_decode(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from ouroboros import obligations, store, task_store

    quiz = {'q': {'state': 'open'}}
    with store.open_store(tmp_path, write=True) as txn:
        for tid in ('current', 'lost'):
            txn.store_task({'task_id': tid, 'status': 'completed', 'owner_quiz': quiz})
        txn.store_task({'task_id': 'other', 'status': 'running'})
        txn.conn.execute("DELETE FROM task_bodies WHERE task_id='lost'")
        txn.put_row('owner_questions', 'orphan', {})
    assert task_store.question_documents(tmp_path, ['orphan']) == {}
    events, members, capture, tuples = [], obligations.members_in, task_store.capture, task_store.Captured.tuples

    @contextmanager
    def reading(root, *, write):
        assert not write
        with store.open_store(root, write=write) as txn:
            events.append(txn)
            yield txn
        events.append('closed')

    def indexed(txn, name):
        assert events == [txn] and txn.conn.in_transaction
        events.append(name)
        return members(txn, name)

    def captured(conn, *args, **kwargs):
        assert events[0].conn is conn and conn.in_transaction
        events.append('page')
        return capture(conn, *args, **kwargs)

    def decoded(page):
        events.append('decode')
        return tuples(page)

    monkeypatch.setattr(task_store, 'open_store', reading)
    monkeypatch.setattr(obligations, 'members_in', indexed)
    monkeypatch.setattr(task_store, 'capture', captured)
    monkeypatch.setattr(task_store.Captured, 'tuples', decoded)
    monkeypatch.setattr(task_store, '_PAGE', 2)
    assert task_store.question_documents(tmp_path) == {
        'current': {'task_id': 'current', 'status': 'completed', 'owner_quiz': quiz, 'owner_wait': None},
        'lost': {}, 'orphan': {}}
    assert events[1:] == ['owner_questions', 'page', 'page', 'closed', 'decode', 'decode']


def test_main_questions_read_underived_flags_in_one_indexed_batch_before_boot(tmp_path, monkeypatch):
    """An old writer leaves NULL on both an asker and a quiet task. The list and count must agree
    with boot's eventual derivation, even when the explicit set also names one of the candidates."""
    from contextlib import contextmanager
    from ouroboros import store, store_import, task_store
    from ouroboros.gateway.main_decisions import main_decisions_snapshot
    from ouroboros.main_room_state import _main_questions, _topology

    askers = ['also-held', 'indexed', 'old']
    for tid in askers:
        write_task_result(tmp_path, tid, 'running', chat_id=1)
        record_asked(tmp_path, tid, quiz_id='q', question='Which?', options=['A', 'B'])
        record_publication(tmp_path, tid, 'q', 1)
    with store.open_store(tmp_path, write=True) as txn:
        for index in range(64):
            txn.store_task({'task_id': f'quiet-{index}', 'status': 'completed'})
        txn.store_task({'task_id': 'empty', 'status': 'completed', 'owner_quiz': {}})
        txn.conn.execute("UPDATE tasks SET has_owner_questions=NULL WHERE task_id IN ('old','empty','also-held')")
        txn.put_row('owner_questions', 'also-held', {})
        txn.conn.execute('ANALYZE tasks')

    reads = []

    @contextmanager
    def traced(root, *, write):
        assert not write
        with store.open_store(root, write=False) as txn:
            reads.append([])
            txn.conn.set_trace_callback(reads[-1].append)
            try:
                yield txn
            finally:
                txn.conn.set_trace_callback(None)

    with monkeypatch.context() as reading:
        reading.setattr(task_store, 'open_store', traced)
        reading.setattr(task_store, '_PAGE', 4)  # a repeated candidate would require a second page
        before = main_decisions_snapshot(tmp_path, [], {})
    assert before['current_questions_complete']
    assert sorted(row['task_id'] for row in before['current_questions']) == askers
    assert _main_questions(tmp_path, _topology(tmp_path)[0]) == ('3', '0', '0')
    [statements] = reads
    [batch] = [sql for sql in statements if 'task_bodies' in sql]
    assert 'empty' in batch and 'quiet-' not in batch
    probes = [sql for sql in statements if 'has_owner_questions' in sql]
    with store.open_store(tmp_path, write=False) as txn:
        plan = [row[3] for sql in probes for row in txn.conn.execute('EXPLAIN QUERY PLAN ' + sql)]
    assert len(probes) == 2 and any('tasks_underived_flags' in step for step in plan), (probes, plan)
    assert any('tasks_has_owner_questions' in step for step in plan), plan
    assert set(task_store.question_documents(tmp_path, ['indexed'])) == {'indexed'}
    assert store_import.ensure_current_store(tmp_path, with_children=False)['flag_rows_derived'] == 3
    assert main_decisions_snapshot(tmp_path, [], {}) == before


@pytest.mark.parametrize('counter', [False, True], ids=['list', 'count'])
def test_switching_the_waiting_task_during_a_read_never_proves_an_empty_list(tmp_path, monkeypatch, counter):
    """B opens and A finishes between selection and projection. A complete read has at least one."""
    import sqlite3
    from contextlib import closing
    from ouroboros import obligations, store
    from ouroboros.gateway.main_decisions import main_decisions_snapshot
    from ouroboros.main_room_state import _main_questions, _topology

    monkeypatch.setattr(store, '_journal_mode', lambda *_: 'WAL')
    for tid in ('first', 'second'):
        write_task_result(tmp_path, tid, 'running', chat_id=1)
    record_asked(tmp_path, 'first', quiz_id='q', question='Which?', options=['A', 'B'])
    record_publication(tmp_path, 'first', 'q', 1)
    members = obligations.members_in
    observed = []

    def switch(txn, name, **kwargs):
        current = members(txn, name, **kwargs)
        if name == 'owner_questions' and not observed:
            observed.append(set(current))
            first = json.loads(txn.body_text('first'))
            second = json.loads(txn.body_text('second'))
            second['owner_quiz'] = first.pop('owner_quiz')
            with closing(sqlite3.connect(store.store_path(tmp_path), timeout=0)) as writer, writer:
                writer.row_factory = sqlite3.Row
                update = store.Txn(writer)
                update.store_task(second)
                update.store_task(first)
        return current

    def read(expected):
        if counter:
            assert _main_questions(tmp_path, _topology(tmp_path)[0]) == ('1', '0', '0')
        else:
            result = main_decisions_snapshot(tmp_path, [], {})
            assert result['current_questions_complete']
            assert [row['task_id'] for row in result['current_questions']] == [expected]

    monkeypatch.setattr(obligations, 'members_in', switch)
    read('first')
    assert observed == [{'first'}] and set(obligations.members(tmp_path, 'owner_questions')) == {'second'}
    read('second')


def test_only_question_membership_failures_are_wrapped(tmp_path, monkeypatch):
    from ouroboros import obligations, store, task_store

    busy = store.StoreBusy('read failed')

    def fail(*args, **kwargs):
        raise busy

    obligations.add(tmp_path, 'owner_questions', 'orphan')
    with monkeypatch.context() as index:
        index.setattr(obligations, 'members_in', fail)
        with pytest.raises(task_store.QuestionIndexUnavailable) as error:
            task_store.question_documents(tmp_path)
        assert error.value.__cause__ is busy
        assert task_store.question_documents(tmp_path, ['orphan']) == {}
    monkeypatch.setattr(task_store, 'capture', fail)
    with pytest.raises(store.StoreBusy) as error:
        task_store.question_documents(tmp_path)
    assert error.value is busy


def test_each_question_read_shares_one_store_wait_through_the_address_or_archive_recheck(tmp_path, monkeypatch):
    from time import monotonic
    from ouroboros import dialogue_import, dialogue_store, store, store_access, store_bindings, task_store

    write_task_result(tmp_path, 'asker', 'running', chat_id=1)
    record_asked(tmp_path, 'asker', quiz_id='q', question='Which?', options=['A', 'B'])
    record_publication(tmp_path, 'asker', 'q', 1)
    dialogue_import.cutover(tmp_path)
    dialogue_store.append(tmp_path, 'chat', {
        'chat_id': 1, 'ts': '2026-11-20T00:00:00+00:00', 'direction': 'out', 'type': 'quiz', 'task_id': 'asker',
        'client_message_id': 'quiz_publication:asker:q', 'text': 'Which?', 'quiz': {'quiz_id': 'q', 'state': 'open'}})
    seen = []

    def watch(module, name):
        original = getattr(module, name)

        def read(*args, **kwargs):
            seen.append((name, store_access._SHARED_DEADLINE.get()))
            return original(*args, **kwargs)
        monkeypatch.setattr(module, name, read)

    watch(task_store, 'question_documents')
    watch(store_bindings, 'slim_rows_in')
    watch(dialogue_store, 'probe_rows')
    watch(dialogue_import, 'coverage')

    def check(start, *reads):
        assert [name for name, _ in seen] == list(reads)
        deadline, = {end for _, end in seen}
        assert deadline is not None and start + store.STORE_WAIT_SEC <= deadline <= monotonic() + store.STORE_WAIT_SEC
        assert store_access._SHARED_DEADLINE.get() is None
        seen.clear()

    start = monotonic()
    detail = detail_client(tmp_path).get('/api/tasks/asker?quiz_id=q')
    assert detail.status_code == 200 and detail.json()['question_rooms']['q']['row_address']
    check(start, 'question_documents', 'slim_rows_in', 'probe_rows')
    start = monotonic()
    assert _rejoin(tmp_path, 'asker', 'gone')[0] == 404
    check(start, 'question_documents', 'probe_rows', 'coverage', 'question_documents', 'probe_rows')


def test_a_missing_question_is_absent_only_when_its_record_was_read(tmp_path, monkeypatch):
    """404 names a question no record holds; a store that cannot be read, whose history is still importing, or that
    knows the task but has no body of it (lost, or set aside by the import) answers 503 instead, so a card never settles
    or resends on a failed read. No outcome is cached. A miss reads the task's document once, and once more only when
    its history is known to be whole; an empty id names nothing to read."""
    from ouroboros import dialogue_import, store, store_import, task_store
    from ouroboros.store import StoreError, StoreMigrating

    question_world(tmp_path)
    dialogue_import.cutover(tmp_path)  # the coverage checks below exercise a planned store
    client, stored, documents = detail_client(tmp_path), task_store.question_documents, []

    def counted(root, task_ids):
        batch = tuple(task_ids)
        documents.append(batch)
        return stored(root, batch)

    def read(address):
        documents.clear()
        response = client.get('/api/tasks/' + address)
        assert response.headers['cache-control'] == 'no-store', address
        return response.status_code, response.json()

    monkeypatch.setattr(task_store, 'question_documents', counted)
    monkeypatch.setattr(task_store, 'exists', lambda *_args: False)  # a later read cannot erase a known task
    monkeypatch.setattr(dialogue_import, 'coverage', lambda *_args, **_kwargs: {'imported': True})
    assert read('context-main?quiz_id=gone') == (404, {'error': 'quiz not found'})
    assert documents == [('context-main',)] * 2
    assert read('nobody?quiz_id=q') == (404, {'error': 'task not found'})
    assert documents == [('nobody',)] * 2
    with store.open_store(tmp_path, write=True) as txn:
        txn.conn.execute("DELETE FROM task_bodies WHERE task_id='hidden-main'")  # its index row stands
        txn.conn.execute("UPDATE task_bodies SET body='{' WHERE task_id='plain-main'")
        txn.conn.execute("UPDATE task_bodies SET body='{}' WHERE task_id='foreign'")
        txn.conn.execute("""UPDATE task_bodies SET body='{"task_id":"other","status":"running"}'
                            WHERE task_id='missing-address'""")
        txn.conn.execute("""UPDATE task_bodies SET body='{"task_id":"converted","status":"running","owner_quiz":[]}'
                            WHERE task_id='converted'""")
        txn.conn.execute("""UPDATE task_bodies SET body='{"task_id":"mid","status":"running","owner_quiz":{"q":0}}'
                            WHERE task_id='mid'""")
        txn.set_meta(store_import.OCCUPIED, {'set-aside': 'quarantined_before_import'})  # no row: its file was refused
        txn.conn.execute("""UPDATE task_bodies SET body=json_set(body,'$.owner_quiz.q.quiz_id','other')
                            WHERE task_id='project-local'""")
    for asker in ('hidden-main', 'plain-main', 'foreign', 'missing-address', 'converted', 'mid', 'set-aside', 'project-local'):
        assert read(f'{asker}?quiz_id=q') == (503, {'error': 'the question could not be read'}), asker
        assert documents == [(asker,)] * 2
        status, receipt = _rejoin(tmp_path, asker, 'q')
        assert (status, receipt['reason_code']) == (503, 'quiz_answer_unconfirmed'), asker

    monkeypatch.setattr(dialogue_import, 'coverage', lambda *_args, **_kwargs: {'imported': False})
    assert read('context-main?quiz_id=gone') == (503, {'error': 'the question could not be read'})
    assert documents == [('context-main',)]
    assert read('context-main?quiz_id=q')[0] == 200, 'a stored question needs no history'
    assert documents == [('context-main',)]

    for failure, body in ((StoreError('damaged'), {'error': 'the question could not be read'}),
                          (StoreMigrating('importing'), {'error': 'the task store is importing; retry shortly',
                                                         'reason_code': 'migrating'})):
        def failing(*_args, failure=failure, **_kwargs):
            raise failure
        monkeypatch.setattr(task_store, 'question_documents', failing)
        assert read('context-main?quiz_id=q') == (503, body)
        assert read('context-main?quiz_id=') == (404, {'error': 'quiz not found'}), 'neither the task nor its history is read'


@pytest.mark.parametrize('cost', [0, float('inf')], ids=['json1', 'raw'])
def test_an_ask_can_precede_the_first_task_status_but_not_supply_a_damaged_one(tmp_path, cost):
    from ouroboros import store, task_store
    from ouroboros.gateway.main_decisions import read_current_questions
    from ouroboros.owner_quiz import record_answered

    record_asked(tmp_path, 'asker', quiz_id='q', question='Which?', options=['A', 'B'])
    record_publication(tmp_path, 'asker', 'q', 1)
    task_store.patch_document(tmp_path, 'asker', lambda row: {**row, 'chat_id': 1, 'cost': cost})
    assert 'status' not in task_store.read_document(tmp_path, 'asker')
    assert [row['quiz_id'] for row in read_current_questions(tmp_path).rows] == ['q']
    client, path = detail_client(tmp_path), '/api/tasks/asker?quiz_id=q'
    assert client.get(path).json()['owner_quiz']['q']['state'] == 'open'
    assert _rejoin(tmp_path, 'asker', 'q')[1]['state'] == 'open'
    record_answered(tmp_path, 'asker', quiz_id='q', option_index=1, request_id='web-1')
    status, receipt = _rejoin(tmp_path, 'asker', 'q')
    assert status == 200 and receipt['duplicate'] and receipt['answered_index'] == 1
    assert receipt['question_delivery']['state'] == 'owed'
    assert client.get(path).json()['owner_quiz']['q']['state'] == 'answered'
    doc = task_store.read_document(tmp_path, 'asker')
    with store.open_store(tmp_path, write=True) as txn:
        txn.conn.execute('UPDATE task_bodies SET body=?', (json.dumps({**doc, 'status': None}),))
    assert client.get(path).status_code == 503
    assert _rejoin(tmp_path, 'asker', 'q')[0] == 503
    doc['owner_quiz']['q']['delivery']['kind'] = []
    with store.open_store(tmp_path, write=True) as txn:
        txn.conn.execute('UPDATE task_bodies SET body=?', (json.dumps(doc),))
    assert _rejoin(tmp_path, 'asker', 'q')[0] == 503


def test_question_reads_default_only_an_omitted_state_and_never_write_it_back(tmp_path):
    from tests._store_shared import read_result, result_signature, seed_result

    states = ('open', 'expired_terminal', 'superseded', 'closed', 'answered')
    blocks = {state: {'quiz_id': state, 'state': state} for state in states}
    blocks['answered'].update(request_id='web-1', answered_index=0)
    blocks['legacy'] = {'quiz_id': 'legacy'}
    invalid = {f'bad-{i}': value for i, value in enumerate([None, False, 0, '', 'waiting', [], {}])}
    blocks.update({qid: {'quiz_id': qid, 'state': value} for qid, value in invalid.items()})
    seed_result(tmp_path, 'asker', {'status': 'running', 'chat_id': 1, 'owner_quiz': blocks})
    before = result_signature(tmp_path, 'asker')
    client = detail_client(tmp_path)
    for qid in blocks:
        response = client.get(f'/api/tasks/asker?quiz_id={qid}')
        assert response.headers['cache-control'] == 'no-store'
        status, receipt = _rejoin(tmp_path, 'asker', qid)
        if qid in invalid:
            assert (response.status_code, status, receipt['reason_code']) == (503, 503, 'quiz_answer_unconfirmed'), qid
            assert 'state' not in receipt
        else:
            state = 'open' if qid == 'legacy' else qid
            assert response.status_code == 200 and response.json()['owner_quiz'][qid]['state'] == state
            assert (status, receipt['state']) == (200 if state == 'answered' else 404, state)
    assert result_signature(tmp_path, 'asker') == before
    assert read_result(tmp_path, 'asker')['owner_quiz'] == blocks


def test_a_question_survives_a_lost_task_index_only_under_its_own_id(tmp_path):
    from ouroboros import store

    quiz = {'quiz_id': 'q', 'state': 'open', 'question': 'Which?', 'options': ['A', 'B']}
    wait = {'quiz_id': 'q', 'state': 'waiting'}
    with store.open_store(tmp_path, write=True) as txn:
        txn.store_task({'task_id': 'asker', 'status': 'running', 'chat_id': 1,
                        'owner_quiz': {'q': quiz}, 'owner_wait': wait})
        txn.conn.execute("DELETE FROM tasks WHERE task_id='asker'")
    client, path = detail_client(tmp_path), '/api/tasks/asker?quiz_id=q'
    found = client.get(path)
    assert (found.status_code, found.headers['cache-control']) == (200, 'no-store')
    assert found.json() == {'task_id': 'asker', 'owner_quiz': {'q': quiz}, 'owner_wait': wait,
                            'question_rooms': {'q': {'state': 'unknown'}}}

    with store.open_store(tmp_path, write=True) as txn:
        txn.conn.execute("UPDATE task_bodies SET body=json_set(body,'$.task_id','other') WHERE task_id='asker'")
    refused = client.get(path)
    assert (refused.status_code, refused.headers['cache-control']) == (503, 'no-store')
    assert refused.json() == {'error': 'the question could not be read'}
    absent = client.get('/api/tasks/other?quiz_id=q')
    assert (absent.status_code, absent.json()) == (404, {'error': 'task not found'})


def test_a_question_asked_between_the_two_reads_is_stated_with_the_wait_of_its_own_read(tmp_path, monkeypatch):
    """The read made once the history is known to be whole answers alone: a question that arrived meanwhile never stands
    beside the wait the first read held."""
    from ouroboros import dialogue_import

    write_task_result(tmp_path, 'asker', 'running', chat_id=1,
                      owner_wait={'wait_id': 'w1', 'quiz_id': 'earlier', 'state': 'resumed', 'resume_reason': 'timeout'})
    dialogue_import.cutover(tmp_path)

    def asked_meanwhile(*_args, **_kwargs):
        write_task_result(tmp_path, 'asker', 'running', owner_wait={'wait_id': 'w2', 'quiz_id': 'q', 'state': 'waiting'})
        record_asked(tmp_path, 'asker', quiz_id='q', question='Which source?', options=['Notes', 'Replication'])
        record_publication(tmp_path, 'asker', 'q', 1)
        return {'imported': True}

    monkeypatch.setattr(dialogue_import, 'coverage', asked_meanwhile)
    one = detail_client(tmp_path).get('/api/tasks/asker?quiz_id=q')
    assert one.status_code == 200 and one.json()['owner_quiz']['q']['state'] == 'open'
    assert one.json()['owner_wait'] == {'quiz_id': 'q', 'state': 'waiting'}


@pytest.mark.parametrize('reader', ['get', 'rejoin'])
def test_a_store_lost_between_the_plan_and_coverage_cannot_prove_absence(tmp_path, monkeypatch, reader):
    from ouroboros import dialogue_import, dialogue_store as ds, store
    from ouroboros.store_access import _PUBLISHED_DIALOGUE

    write_task_result(tmp_path, 'asker', 'running')
    dialogue_import.cutover(tmp_path)
    identity, replan = store.file_identity, dialogue_import.legacy_replan_owed
    observed = []

    def lost_after_plan(root, *, only_stream):
        owed = replan(root, only_stream=only_stream)
        observed.append((only_stream, _PUBLISHED_DIALOGUE.get()))
        return owed

    def visible(path):
        return None if observed and path == ds.path(tmp_path) else identity(path)

    monkeypatch.setattr(store, 'file_identity', visible)
    monkeypatch.setattr(ds, 'holds_dialogue_files', lambda *a, **kw: pytest.fail('checked both streams'))
    monkeypatch.setattr(dialogue_import, 'legacy_replan_owed', lost_after_plan)
    if reader == 'get':
        response = detail_client(tmp_path).get('/api/tasks/asker?quiz_id=q')
        assert (response.status_code, response.headers['cache-control']) == (503, 'no-store')
    else:
        status, receipt = _rejoin(tmp_path, 'asker', 'q')
        assert (status, receipt['reason_code']) == (503, 'quiz_answer_unconfirmed')
    assert observed == [('chat', True)]


@pytest.mark.parametrize('gap_stream, miss_status', [('chat', 503), ('progress', 404)])
def test_an_answer_its_projection_let_go_is_read_from_its_history_row(tmp_path, gap_stream, miss_status):
    """A settled answer can leave the task's bounded projection. The card that still holds an unconfirmed answer to it
    then reads the recorded winner in its own room, so it settles and offers no second send. The row is enough also
    when the task's body is gone. A skipped chat line leaves a miss unproven. Progress holds no answers."""
    from ouroboros import dialogue_import, store
    from tests._dialogue import seed

    question_world(tmp_path)
    seed(tmp_path, archives={f'{gap_stream}_20261119T000000.jsonl': [b'{"type":"quiz_answer",\n']})
    seed(tmp_path, archives={'chat_20261120T000000.jsonl': [
        {'ts': '2026-11-20T00:00:00+00:00', 'direction': 'system', 'type': 'quiz_answer', 'source': 'owner_quiz_answer',
         'chat_id': 1, 'task_id': 'plain-main', 'client_message_id': 'quiz_answer:plain-main:let-go',
         'text': 'The owner answered.',
         'quiz': {'quiz_id': 'let-go', 'state': 'answered', 'request_id': 'web-1', 'answered_index': 0,
                  'comment': 'First', 'delivery': {'kind': 'answer', 'state': 'owed'}}},
        {'ts': '2026-11-20T00:00:00+00:00', 'direction': 'system', 'type': 'quiz_answer', 'source': 'owner_quiz_answer',
         'chat_id': 1, 'task_id': 'plain-main', 'client_message_id': 'quiz_answer:plain-main:legacy',
         'quiz': {'quiz_id': 'legacy', 'state': 'answered', 'answered_index': 1}},
        {'ts': '2026-11-20T00:00:01+00:00', 'direction': 'system', 'type': 'quiz_answer', 'source': 'owner_quiz_answer',
         'chat_id': 1, 'task_id': 'plain-main', 'client_message_id': 'quiz_answer:plain-main:broken',
         'quiz': {'quiz_id': 'broken', 'state': None, 'request_id': 'web-1'}}]})
    client = detail_client(tmp_path)
    assert client.get('/api/tasks/plain-main?quiz_id=let-go').status_code == 503, 'its history is still to import'
    dialogue_import.cutover(tmp_path)
    dialogue_import.run_dialogue_import(tmp_path)
    coverage = dialogue_import.coverage(tmp_path, gap_stream)
    assert coverage['imported'] and coverage['gaps'] == 1
    miss = client.get('/api/tasks/plain-main?quiz_id=missing')
    assert (miss.status_code, miss.headers['cache-control']) == (miss_status, 'no-store')
    assert miss.json() == {'error': 'the question could not be read' if gap_stream == 'chat' else 'quiz not found'}
    assert _rejoin(tmp_path, 'plain-main', 'missing')[0] == miss_status
    assert client.get('/api/tasks/plain-main?quiz_id=broken').status_code == 503
    assert _rejoin(tmp_path, 'plain-main', 'broken')[0] == 503
    legacy = client.get('/api/tasks/plain-main?quiz_id=legacy')
    assert legacy.json()['owner_quiz']['legacy'] == {'quiz_id': 'legacy', 'state': 'answered', 'answered_index': 1}
    status, receipt = _rejoin(tmp_path, 'plain-main', 'legacy')
    assert (status, receipt['reason_code']) == (503, 'quiz_answer_unconfirmed') and 'state' not in receipt
    assert client.get('/api/tasks/plain-main?quiz_id=q').status_code == 200
    detail = client.get('/api/tasks/plain-main?quiz_id=let-go').json()
    assert detail['owner_quiz'] == {'let-go': {'quiz_id': 'let-go', 'state': 'answered', 'request_id': 'web-1',
                                               'answered_index': 0, 'comment': 'First'}}, 'its frozen delivery is not today\'s'
    assert detail['question_rooms']['let-go'] == {'state': 'known', 'chat_id': 1, 'project_id': ''}
    with store.open_store(tmp_path, write=True) as txn:
        txn.conn.execute("DELETE FROM task_bodies WHERE task_id='plain-main'")
    bodyless = client.get('/api/tasks/plain-main?quiz_id=let-go')
    assert (bodyless.status_code, bodyless.json()['owner_quiz']) == (200, detail['owner_quiz'])
    status, receipt = _rejoin(tmp_path, 'plain-main', 'let-go')
    assert (status, receipt['duplicate'], receipt['comment']) == (200, True, 'First')
    assert 'question_delivery' not in receipt


def test_a_published_question_opens_without_importing_its_chat_row(tmp_path, monkeypatch):
    from ouroboros import dialogue_import, dialogue_store as ds
    from tests._dialogue import confirm_first_use, seed

    confirm_first_use(tmp_path)
    write_task_result(tmp_path, 'asker', 'running', chat_id=1)
    record_asked(tmp_path, 'asker', quiz_id='q', question='Which?', options=['A', 'B'])
    record_publication(tmp_path, 'asker', 'q', 1)
    seed(tmp_path, live={'chat': [{'ts': '2026-11-20T00:00:00Z', 'chat_id': 1, 'direction': 'out', 'type': 'quiz',
                                  'task_id': 'asker', 'client_message_id': 'quiz_publication:asker:q',
                                  'quiz': {'quiz_id': 'q', 'state': 'open'}}]})
    live = tmp_path / ds.LIVE_REL['chat']
    before = live.read_bytes()
    assert not ds.present(tmp_path)
    monkeypatch.setattr(dialogue_import, 'cutover', lambda *a, **kw: pytest.fail('GET started dialogue cutover'))
    response = detail_client(tmp_path).get('/api/tasks/asker?quiz_id=q')
    assert response.status_code == 200 and response.json()['owner_quiz']['q']['publication_chat_id'] == 1
    assert not ds.present(tmp_path) and live.read_bytes() == before
    assert response.json()['question_rooms']['q'] == {'state': 'known', 'chat_id': 1, 'project_id': ''}


@pytest.mark.parametrize('planned', [False, True], ids=['before-cutover', 'after-cutover'])
def test_a_question_miss_ignores_live_and_rotated_progress(tmp_path, planned):
    import os
    from ouroboros import dialogue_import, dialogue_store as ds
    from tests._dialogue import confirm_first_use, seed

    confirm_first_use(tmp_path)
    write_task_result(tmp_path, 'asker', 'running', chat_id=1)
    if planned:
        seed(tmp_path, live={'chat': [{'chat_id': 1, 'direction': 'out', 'text': 'Already imported'}]})
        dialogue_import.cutover(tmp_path)
    seed(tmp_path, live={'progress': [{'task_id': 'asker', 'type': 'send_message', 'text': 'Working'}]})
    client, path = detail_client(tmp_path), '/api/tasks/asker?quiz_id=gone'
    assert client.get(path).status_code == 404
    archive = tmp_path / 'archive'
    archive.mkdir(exist_ok=True)
    moved = archive.stat().st_mtime_ns + 1_000_000_000
    (tmp_path / ds.LIVE_REL['progress']).rename(archive / 'progress_20261120T000000.jsonl')
    os.utime(archive, ns=(moved, moved))  # even on a coarse clock, the archive stamp changed
    miss = client.get(path)
    assert (miss.status_code, miss.json()) == (404, {'error': 'quiz not found'})
    assert _rejoin(tmp_path, 'asker', 'gone')[0] == 404
    assert ds.present(tmp_path) == planned
    if planned:
        assert dialogue_import.legacy_replan_owed(tmp_path), 'GET must leave the progress rotation for boot'


def test_a_question_miss_before_cutover_needs_a_readable_archive(tmp_path, monkeypatch):
    import os
    from ouroboros import dialogue_store as ds

    write_task_result(tmp_path, 'asker', 'running', chat_id=1)
    archive = tmp_path / 'archive'
    archive.mkdir(exist_ok=True)
    client, path = detail_client(tmp_path), '/api/tasks/asker?quiz_id=gone'
    scandir = os.scandir

    def denied(directory):
        if directory == archive:
            raise PermissionError(directory)
        return scandir(directory)

    with monkeypatch.context() as unreadable:
        unreadable.setattr(os, 'scandir', denied)
        miss = client.get(path)
        assert (miss.status_code, miss.headers['cache-control']) == (503, 'no-store')
        assert miss.json() == {'error': 'the question could not be read'}
        assert _rejoin(tmp_path, 'asker', 'gone')[0] == 503
    confirmed = client.get(path)
    assert (confirmed.status_code, confirmed.headers['cache-control']) == (404, 'no-store')
    assert confirmed.json() == {'error': 'quiz not found'}
    assert not ds.present(tmp_path)


@pytest.mark.parametrize('rotated', [False, True], ids=['live', 'rotated'])
def test_a_question_miss_waits_for_an_older_writers_tail(tmp_path, monkeypatch, rotated):
    """A completed ledger cannot account for a closure written to files after the switch back."""
    from ouroboros import dialogue_import
    from tests._dialogue import confirm_first_use, seed

    confirm_first_use(tmp_path)
    write_task_result(tmp_path, 'asker', 'running', chat_id=1)
    record_asked(tmp_path, 'asker', quiz_id='current', question='Which?', options=['A', 'B'])
    record_publication(tmp_path, 'asker', 'current', 1)
    dialogue_import.cutover(tmp_path)
    quiz = {'quiz_id': 'earlier', 'state': 'closed', 'closed_reason': 'Already resolved'}
    row = {'ts': '2026-11-20T00:00:00+00:00', 'direction': 'system', 'type': 'quiz_closed',
           'source': 'owner_question_close', 'chat_id': 1, 'task_id': 'asker',
           'client_message_id': 'quiz_closed:asker:earlier', 'quiz': quiz}
    if rotated:
        seed(tmp_path, archives={'chat_20261120T000000.jsonl': [row]})
    else:
        seed(tmp_path, live={'chat': [row]})
    assert dialogue_import.coverage(tmp_path, 'chat')['imported']
    client, path = detail_client(tmp_path), '/api/tasks/asker?quiz_id='
    miss = client.get(path + 'earlier')
    assert (miss.status_code, miss.headers['cache-control']) == (503, 'no-store')
    assert _rejoin(tmp_path, 'asker', 'earlier')[0] == 503
    assert client.get(path + 'current').status_code == 200
    assert dialogue_import.legacy_replan_owed(tmp_path), 'GET must leave the tail for the importer'

    dialogue_import.run_dialogue_import(tmp_path)
    monkeypatch.setattr(dialogue_import, '_archive_tails', lambda *_: pytest.fail('unchanged archive listed'))
    found = client.get(path + 'earlier')
    assert (found.status_code, found.json()['owner_quiz']) == (200, {'earlier': quiz})
    status, receipt = _rejoin(tmp_path, 'asker', 'earlier')
    assert (status, receipt['state'], receipt['closed_reason']) == (404, 'closed', quiz['closed_reason'])
    confirmed = client.get(path + 'gone')
    assert (confirmed.status_code, confirmed.headers['cache-control']) == (404, 'no-store')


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
