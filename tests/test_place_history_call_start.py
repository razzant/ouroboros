"""A call's failed start reaches a place's history as the one System line its attempt kept.

The row is the terminal projection's own (``terminal_projection._project_row``): synthetic facts through the real
store and reader, no connector, model, hub or phone runs.
"""
from ouroboros import dialogue_store as ds
from ouroboros.presence_recovery import CALL_START_FAILED, CALL_START_FAILED_DETAIL
from ouroboros.terminal_projection import _project_row
from tests.place_history_scenario import scenario

OPENING = 'Please check **frame 6**.'


def _notice(root, task, *, status='failed', reason=CALL_START_FAILED, call_id='call-1'):
    """The System line the terminal projection writes for this attempt's stored task."""
    metadata = {**task['metadata'], 'execution_transport': {'kind': 'live_conversation', 'call_id': call_id}}  # the event stays
    stored = {**task, 'status': status, 'reason_code': reason, 'result': CALL_START_FAILED_DETAIL, 'metadata': metadata}
    ready = {'summary_id': 'task-terminal:' + task['id'], 'token': 'ready-1', 'terminal_time': '2026-10-26T10:00:00Z'}
    return _project_row(task['id'], stored, {'ts': '2026-10-26T10:00:00Z', 'chat_id': task['chat_id']}, ready)


def _rows_with_facts(client, chat_id):
    page = client.get('/api/chat/history', params={'chat_id': chat_id}).json()
    return [row for row in page['messages'] if 'place_history' in row], page


def test_the_call_start_failure_of_this_attempt_is_read_beside_its_ringing(tmp_path, monkeypatch):
    client, place, task, _event = scenario(tmp_path, monkeypatch)
    notice = _notice(tmp_path, task)
    assert notice['type'] == 'terminal_incident' and notice['text'] == CALL_START_FAILED_DETAIL
    ds.append(tmp_path, 'chat', notice)
    rows, page = _rows_with_facts(client, task['chat_id'])
    failed, = [row for row in rows if row['text'] == CALL_START_FAILED_DETAIL]
    opening, = [row for row in rows if row['text'] == OPENING]
    assert failed['role'] == 'system'
    assert failed['place_history'] == {'kind': 'call_start_failed'}
    # The same attempt: the notice names the task the opening started and the arrival that opened the call.
    assert failed['task_id'] == opening['task_id'] == task['id']
    arrival, = [row.row for row in ds.iter_rows(tmp_path, 'chat') if row.row.get('text') == OPENING]
    assert notice['presence_recovery']['source_event_id'] == arrival['presence_provenance']['source_event_id'] == 'qa-event'
    assert notice['presence_provenance']['source_event_id'] == 'qa-event'
    assert notice['presence_provenance']['place_id'] == place.place_id
    assert [row['text'] for row in page['messages']].index(CALL_START_FAILED_DETAIL) > \
        [row['text'] for row in page['messages']].index(OPENING)
    assert sum(row['text'] == CALL_START_FAILED_DETAIL for row in page['messages']) == 1, 'one line, not a copy'
    assert all(row['text'] not in {'PRIVATE THOUGHT', 'TECHNICAL EVIDENCE'} for row in rows), 'no technical row gains facts'
    stored = [row.row for row in ds.iter_rows(tmp_path, 'chat') if row.row.get('text') == CALL_START_FAILED_DETAIL]
    assert stored == [notice], 'the source row is read, never rewritten'
    kept = notice['presence_recovery']
    assert (kept['turn_ref'], kept['code']) == (task['id'], CALL_START_FAILED)
    assert kept['source_event_id'] == notice['presence_provenance']['source_event_id']
    client.close()


def test_stop_untyped_lookalikes_and_another_attempts_notice_stay_out(tmp_path, monkeypatch):
    client, place, task, _event = scenario(tmp_path, monkeypatch)
    chat_id = task['chat_id']
    # The owner's Stop before the start: an ordinary summary row, as before.
    stopped = _notice(tmp_path, task, status='cancelled', reason='cancelled')
    assert stopped['type'] == 'task_summary' and stopped['text'].startswith('Stopped. Root task ')
    ds.append(tmp_path, 'chat', stopped)
    # Same words and type, but no typed failure of a call: not classified by its text.
    ds.append(tmp_path, 'chat', {'ts': '2026-10-26T10:00:01Z', 'direction': 'system', 'type': 'terminal_incident',
                                 'chat_id': chat_id, 'task_id': task['id'], 'status': 'failed', 'text': CALL_START_FAILED_DETAIL})
    # A failed start that names another task than its own attempt: not this attempt's line.
    other = _notice(tmp_path, task)
    ds.append(tmp_path, 'chat', {**other, 'task_id': 'another-task'})
    # A failed start without its call: no typed call to bind the notice to.
    ds.append(tmp_path, 'chat', {**other, 'presence_recovery': {**other['presence_recovery'], 'call_id': ''}})
    rows, _page = _rows_with_facts(client, chat_id)
    texts = [row['text'] for row in rows]
    assert CALL_START_FAILED_DETAIL not in texts
    assert not any(row['text'].startswith('Stopped. Root task ') for row in rows)
    assert OPENING in texts, 'the opening rings as before'
    assert len([row.row for row in ds.iter_rows(tmp_path, 'chat')
                if row.row.get('text') in {CALL_START_FAILED_DETAIL, stopped['text']}]) == 4, 'stored, merely not shown'
    client.close()
