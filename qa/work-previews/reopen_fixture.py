"""Synthetic late owner-quiz names, actual terminal publisher, namer, gateway GET. Run from repo."""
import asyncio
import json
from types import SimpleNamespace
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path.cwd()))
import pytest
from ouroboros import dialogue_store as ds
from ouroboros.gateway.ws import _encode
from ouroboros.owner_quiz import STATE_ANSWERED
from ouroboros.project_dialogue import append_terminal_task_projection
from ouroboros.project_naming import late_input_names
from ouroboros.task_results import load_task_result, write_task_result
from tests import test_continue_stable_name as naming
from tests._dialogue import healthy_main_fixture
from tests._store_shared import delete_result, seed_result
from ouroboros.gateway.history import make_chat_history_endpoint

LINE = 'Ready! also checked the tables.'
GIST = LINE + ' Other facts.'


def build(root, mp):
    healthy_main_fixture.__wrapped__(root)
    env = naming.env.__wrapped__(root, mp)
    frames = {}
    for tid, admission in [('unnamed', ''), ('same-name', 'Ready!'), ('different-name', 'Which tables'), ('pruned-name', 'Ready!'), ('different-attempt', 'Which tables')]:
        late = {'task_id':'synthetic-asker', 'quiz_id':tid,
                'answer_snapshot': {'task_id':'synthetic-asker', 'quiz': {'quiz_id':tid, 'question':admission,
                                     'state':STATE_ANSWERED, 'answered_after_terminal':True}}}
        meta = {'late_answer':late, 'root_task_id':tid, 'delegation_role':'root'}
        if not admission:
            del meta['late_answer']
        name, naming_input = late_input_names(root, meta, 'Check the tables.') or ('', 'Check the tables.')
        assert name == admission and naming_input
        task = {'id':tid, 'chat_id':1, 'root_task_id':tid, 'delegation_role':'root', 'task_attempt':1,
                '_is_direct_chat':True, 'suggested_name':name, 'metadata':meta}
        write_task_result(root, tid, 'running', **{k:v for k,v in task.items() if k!='id'})
        progress = {'task_id':tid, 'chat_id':1, 'direction':'out', 'text':'Checking ' + tid, 'is_progress':True,
                    'narration':True, 'task_attempt':1, 'ts':'2026-01-01T10:00:00+00:00'}
        ds.append(root, 'progress', progress)
        def finish():
            result = write_task_result(root, tid, 'completed', wake_summary=GIST, result='Checked the tables.',
                                       tool_calls=3, loop_outcome={'usage':{'total_rounds':4}},
                                       terminal_origin='model_final', _terminal_observed=True)
            assert append_terminal_task_projection(root, tid, task, result, {'chat_id':1, 'task_attempt':1})
            frames[tid] = {'progress':progress, 'end':json.loads(_encode({'type':'log','data':{
                **result,'type':'task_done','outcome_final':True,'ts':result['ts']}}))}
        [event] = naming._late_namer(env, mp, tid, finish, 'Ready!')
        handle, emitted = naming._live(env)
        handle(event)
        assert emitted == [{'type':'task_named','task_id':tid,'suggested_name':'Ready!','model_coined':True}], emitted
        assert load_task_result(root, tid)['model_coined_name'] == 'Ready!'
        frames[tid]['name'] = emitted[0]
        if tid == 'pruned-name':
            delete_result(root, tid)
        if tid == 'different-attempt':
            # Seed a synthetic newer terminal directly. The ordinary writer correctly rejects an
            # unadmitted advance. The first publication is real and stays untouched.
            seed_result(root, tid, {**load_task_result(root, tid), 'task_attempt':2,
                'suggested_name':'Second title', 'title':'Second title', 'model_coined_name':None,
                'wake_summary':'Second attempt finished.', 'tool_calls':7,
                'loop_outcome':{'usage':{'total_rounds':8}}, 'terminal_time':None})
    history = asyncio.run(make_chat_history_endpoint(root)(SimpleNamespace(query_params={'chat_id':'1'})))
    assert history.status_code == 200, history.body
    return json.loads(history.body), frames


if __name__ == '__main__':
    dest = Path(sys.argv[1])
    with TemporaryDirectory(prefix='synthetic-card-reopen-') as temp, pytest.MonkeyPatch.context() as mp:
        history, frames = build(Path(temp), mp)
        dest.write_text(json.dumps({'history':history, 'frames':frames}, indent=2) + '\n')
        for r in history['messages']:
            print(r.get('task_id'), r.get('system_type'), 'row', tuple(r.get(k) for k in ('task_attempt','suggested_name','title','named_by_summary','wake_summary')),
                  'receipt', tuple(r.get('historical_terminal',{}).get(k) for k in ('task_attempt','suggested_name','title','named_by_summary')),
                  'current', tuple(r.get('current_outcome',{}).get(k) for k in ('task_attempt','suggested_name','title','named_by_summary')))
