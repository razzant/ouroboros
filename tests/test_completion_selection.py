"""Author completion is explicit after a hold, with exact bytes and observed work."""
import hashlib
import json
import pathlib
import queue
import re
from types import SimpleNamespace

import pytest

import ouroboros.loop as loop
from ouroboros.delivery_facts import FACTS_NOTED_CONTROL, FACTS_NOTED_LINE, FACTS_NOTED_QUIET, note_delivery_facts
from ouroboros.loop_delivery import DeliveryCandidate, selected_completion_text
from ouroboros.outcomes import derive_loop_outcome
from ouroboros.tools.registry import ToolRegistry


def finish(answer=None, *, action='finish', **kw):
    arguments = {'action': action, **kw}
    if answer is not None:
        arguments['answer'] = answer
    return {'role': 'assistant', 'content': None, 'tool_calls': [{
        'id': 'complete', 'type': 'function',
        'function': {'name': 'finish_task', 'arguments': json.dumps(arguments)},
    }]}


def hold_first_delivery(monkeypatch):
    """Hold the first delivery once at the host's result-review step, then let it pass.

    ``result_review_at_delivery`` is the delivery-time host step whose ``True`` holds
    the answer for another turn; it records the content it was asked about."""
    seen = []

    def review(_ctx, content, _trace, _hold):
        seen.append(content)
        return len(seen) == 1

    monkeypatch.setattr('ouroboros.tools.review_result.result_review_at_delivery', review)
    return seen


@pytest.fixture
def turn(tmp_path, monkeypatch):
    monkeypatch.setenv('OUROBOROS_TASK_REVIEW_MODE', 'off')
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    registry._ctx.is_direct_chat = True
    calls, notes = [], []
    def run(responses, incoming=None):
        iterator = iter(responses)
        def respond(_llm, messages, *_a, **_kw):
            calls.append(json.loads(json.dumps(messages)))
            response = next(iterator)
            return (response() if callable(response) else response), 0.0
        monkeypatch.setattr(loop, 'call_llm_with_retry', respond)
        return loop.run_llm_loop([{'role': 'user', 'content': 'Please help'}], registry,
            SimpleNamespace(default_model=lambda: 'test-model'), tmp_path / 'logs',
            lambda text, **_kw: notes.append(text), incoming if incoming is not None else queue.Queue(),
            task_id='author-task', drive_root=tmp_path)
    return registry, calls, notes, run


def test_plain_reply_and_voluntary_selection_need_one_round(turn):
    registry, calls, notes, run = turn
    text, usage, trace = run([finish('Hi')])
    assert text == 'Hi' and len(calls) == 1
    assert trace['tool_calls'][0]['completion_control'] is True
    assert 'task_completion' not in trace


@pytest.mark.parametrize('statement', [None, 'Solo would have avoided coordination; parallel checks helped.'])
def test_accepted_completion_retains_only_an_authored_swarm_comparison(turn, tmp_path, statement):
    from ouroboros.swarm_receipt import publish
    from ouroboros.task_results import write_task_result

    registry, calls, notes, run = turn
    write_task_result(tmp_path, 'author-task', 'running')
    schema = registry.get_schema_by_name('finish_task')['function']['parameters']['properties']
    assert schema['swarm_comparison']['type'] == 'string'
    kwargs = {'swarm_comparison': statement} if statement is not None else {}
    text, usage, trace = run([finish('Done.', **kwargs)])
    assert text == 'Done.' and len(calls) == 1
    comparison = publish(tmp_path, 'author-task')['mind_comparison']
    if statement is None:
        assert comparison['state'] == 'not_recorded'
    else:
        assert comparison == {'source': 'task.swarm_comparison', 'author': 'mind', 'value': statement}
    assert registry.get_schema_by_name('finish_task')['function']['parameters']['properties'] == schema


def test_held_completion_does_not_publish_its_swarm_comparison(turn, tmp_path, monkeypatch):
    from ouroboros.task_results import load_task_result, write_task_result

    registry, calls, notes, run = turn
    write_task_result(tmp_path, 'author-task', 'running')
    hold_first_delivery(monkeypatch)
    text, usage, trace = run([finish('Held answer', swarm_comparison='An unaccepted comparison'), finish('Done.')])
    assert text == 'Done.' and len(calls) == 2
    assert 'swarm_comparison' not in load_task_result(tmp_path, 'author-task')


@pytest.mark.parametrize('statement, accepted', [('An authored comparison', True), (17, False)])
def test_swarm_comparison_argument_is_text_without_deciding_completion(turn, statement, accepted):
    from ouroboros.tools.control_runtime import _finish_task

    registry, calls, notes, run = turn
    result = _finish_task(registry._ctx, action='finish', answer='Done.', swarm_comparison=statement)
    assert ('completion_requested' in result) is accepted
    assert ('swarm_comparison must be text' in result) is not accepted


def test_retained_report_interim_then_short_complete_selection(turn, monkeypatch):
    registry, calls, notes, run = turn
    review_calls = hold_first_delivery(monkeypatch)
    report = 'The retained report is intentionally much longer than the final correction.'
    text, usage, trace = run([{'content': report}, {'content': 'Checking.'},
        {'content': 'Checking.'}, finish('No.')])
    assert text == 'No.' and review_calls == [report, 'No.']
    assert len(calls) == 4
    for previous, current in zip(calls[1:], calls[2:]):
        assert current[:len(previous)] == previous
        assert len(current) > len(previous) and current[-1]['role'] == 'user'
    assert sum(row.get('role') == 'assistant' and row.get('content') == 'Checking.' for row in calls[-1]) == 2


def test_select_latest_whole_held_response_without_regeneration(turn, monkeypatch):
    registry, calls, notes, run = turn
    seen = hold_first_delivery(monkeypatch)
    replacement = 'Correction: yes.'
    text, _, _ = run([{'content': 'Original long report.'}, {'content': replacement},
        finish(answer_sha256=hashlib.sha256(replacement.encode()).hexdigest())])
    assert text == replacement and seen == ['Original long report.', replacement]


@pytest.mark.parametrize(("failure", "position"), [(False, 0), (True, 1)])
def test_same_response_work_result_requires_actual_observation(turn, position, failure):
    registry, calls, notes, run = turn
    registry.override_handler('chat_history', lambda _ctx, **kw: 'ERROR: TOOL_ERROR: failed read' if failure else 'read result')
    response = finish('Chosen before the result')
    response['tool_calls'].insert(position, {'id': 'read', 'type': 'function', 'function': {
        'name': 'chat_history', 'arguments': '{}'}})
    text, _, trace = run([response, finish('Now informed')])
    assert text == 'Now informed' and len(calls) == 2
    assert trace['completion_refusals'][0]['reason'].startswith('unobserved_tool_results')
    assert 'read result' in str(calls[-1]) or 'failed read' in str(calls[-1])


@pytest.mark.parametrize(("failure", "name"), [(False, 'enable_tools'), (True, 'list_available_tools')])
def test_schema_bookkeeping_exempts_only_successful_results(turn, name, failure):
    registry, calls, notes, run = turn
    response = finish('Chosen before the result')
    arguments = {'tools': 'finish_task'} if name == 'enable_tools' else {}
    response['tool_calls'].insert(0, {'id': 'schema', 'type': 'function', 'function': {
        'name': name, 'arguments': '{bad json' if failure else json.dumps(arguments)}})
    text, _, trace = run([response, finish('Now informed')])
    assert trace['tool_calls'][0]['is_error'] is failure
    assert len(calls) == (2 if failure else 1)
    assert text == ('Now informed' if failure else 'Chosen before the result')
    if failure:
        assert trace['completion_refusals'][0]['reason'].startswith('unobserved_tool_results')
    else:
        assert not trace.get('completion_refusals')


@pytest.mark.parametrize(("answer", "held", "name", "arguments"), [
    pytest.param('written', False, 'chronicle_write', {'kind': 'page', 'text': 'What I did'}, id='written-False-chronicle_write-arguments0'),
    pytest.param('⚠️ PARTIAL_WRITE: two decisions not recorded', True, 'memory_mark', {}, id='⚠️ PARTIAL_WRITE: two decisions not recorded-True-memory_mark-arguments1'),
    pytest.param('⚠️ TOOL_ERROR: write failed', True, 'update_scratchpad', {'content': 'Next: the docs'}, id='⚠️ TOOL_ERROR: write failed-True-update_scratchpad-arguments2'),
])
def test_a_receipt_write_rides_with_the_answer_unless_it_said_more(turn, name, arguments, answer, held):
    """The page, a note or an addressed message written in the finishing response does not cost
    the answer a round (owner decision 27.10); a warning or a failure from it is read first."""
    registry, calls, notes, run = turn
    registry.override_handler(name, lambda _ctx, **kw: answer)
    response = finish('The asked fact')
    response['tool_calls'].insert(0, {'id': 'receipt', 'type': 'function', 'function': {
        'name': name, 'arguments': json.dumps(arguments)}})
    text, _, trace = run([response, finish('Read it first')])
    assert len(calls) == (2 if held else 1)
    assert text == ('Read it first' if held else 'The asked fact')
    assert bool(trace.get('completion_refusals')) is held


def test_only_an_ok_receipt_write_skips_the_read_before_finish():
    from ouroboros.tool_capabilities import COMPLETION_RECEIPT_TOOLS, completion_observation_calls

    def call(tool, code='OK', is_error=False):
        return {'tool': tool, 'tool_result_code': code, 'is_error': is_error}

    assert completion_observation_calls([call(name) for name in sorted(COMPLETION_RECEIPT_TOOLS)]) == []
    held = [call('tell_task', 'LEGACY_WARNING'), call('forward_to_worker', 'TOOL_ERROR', True),
            call('update_identity'), call('update_world'), call('read_file'), call('verify_and_record'),
            call('a_tool_added_later'), call('chronicle_write', None)]
    assert completion_observation_calls(held) == held


def test_stop_avoids_reviews_nudges_and_question_parking(turn, monkeypatch):
    registry, calls, notes, run = turn
    monkeypatch.setattr('ouroboros.tools.review_result.result_review_at_delivery',
                        lambda *a, **kw: pytest.fail('stop purchased a review'))
    for name in ('_maybe_inject_finalization_nudges', 'wait_after_tools', '_finish_tool_round_budget'):
        monkeypatch.setattr(loop, name, lambda *a, **kw: pytest.fail('stop purchased/parked/advanced'))
    text, _, trace = run([finish('Work remains.', action='stop', rationale='The child has not answered.')])
    assert text == 'Work remains.' and len(calls) == 1
    assert trace['task_completion']['rationale'] == 'The child has not answered.'
    axes = derive_loop_outcome(text, {}, trace)['outcome_axes']
    assert axes['objective']['reason'] == 'author_stop'
    assert axes['execution']['task_completion']['action'] == 'stop'


@pytest.mark.parametrize('pending_review', ['wait', 'finish', None])
def test_a_stop_ends_in_its_batch_and_names_pending_review_as_its_own_key(turn, monkeypatch, pending_review):
    """A stop waits for nothing: pending_review is accepted on a root and has no effect on it. The receipt names it as
    its own key, never in ``ignored`` (whose emptiness keeps a root's summary), and a stop without it is unchanged."""
    registry, calls, notes, run = turn
    for name in ('wait_after_tools', 'park_for_left_review', '_finish_tool_round_budget'):
        monkeypatch.setattr(loop, name, lambda *a, **kw: pytest.fail('a stop parked or bought a round'))
    chosen = {'pending_review': pending_review} if pending_review else {}
    text, usage, trace = run([finish('Work remains.', action='stop', rationale='The review is still running.',
                                     summary='Stopped at an honest midpoint.', **chosen)])
    assert text == 'Work remains.' and len(calls) == 1
    assert usage['wake_summary'] == 'Stopped at an honest midpoint.'
    receipt = json.loads(trace['tool_calls'][0]['result'])
    assert {key: receipt[key] for key in ('status', 'action')} == {'status': 'completion_requested', 'action': 'stop'}
    assert 'ignored' not in receipt
    if pending_review:
        assert receipt['pending_review'].startswith(pending_review) and 'no effect on a stop' in receipt['pending_review']
    else:
        assert set(receipt) == {'status', 'completion_control', 'action'}


def test_a_stop_over_a_review_it_left_running_still_ends_in_its_batch(turn, monkeypatch):
    """The incident's shape: the root left its change review for a message, then stops with pending_review="wait".
    The stop waits for nothing (no park on the left review, no wait after the batch, no extra round) and its
    receipt says the argument had no effect; the review it left is still running and unread."""
    from ouroboros.review_pause import PROCESS_TOKEN

    registry, calls, notes, run = turn
    waits = []

    def leave_the_wave(ctx, _resolved_binding=None, **_kw):  # the registry's target-sensitive form
        ctx._left_review_wait = {"surface": "change", "binding": "change-review:k", "retry_key": "k",
                                 "owner": PROCESS_TOKEN, "done": False, "msg_id": "change-review-settled:k",
                                 "record_id": "rl-left"}
        return json.dumps({"record_id": "rl-left", "state": "pending"})

    registry.override_handler('review_change', leave_the_wave)
    monkeypatch.setattr(loop, 'wait_after_tools', lambda *a, **kw: waits.append(len(calls)))
    monkeypatch.setattr(loop, 'park_for_left_review', lambda *a, **kw: pytest.fail('a stop parked on its left review'))
    review = {'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'review', 'type': 'function', 'function': {
        'name': 'review_change', 'arguments': json.dumps({'subject': 'worktree'})}}]}
    left = []

    def stop():
        left.append(dict(registry._ctx._left_review_wait or {}))  # what the stop is chosen over
        return finish('Not done: my review still runs.', action='stop', pending_review='wait',
                      rationale='Ending while my review runs.', summary='Stopped mid-review.')

    text, usage, trace = run([review, stop])
    assert text == 'Not done: my review still runs.' and len(calls) == 2
    assert left[0].get('record_id') == 'rl-left' and left[0]['done'] is False, 'the left review was still running'
    assert waits == [1], 'only the review batch rejoined the wait tail; the stop batch ended'
    assert usage['wake_summary'] == 'Stopped mid-review.'
    assert trace['task_completion']['rationale'] == 'Ending while my review runs.'
    receipt = json.loads(trace['tool_calls'][-1]['result'])
    assert 'no effect on a stop' in receipt['pending_review']


def test_completion_conflict_preserves_sources_and_requires_reselection(turn):
    registry, calls, notes, run = turn
    response = finish('first')
    second = finish('second')['tool_calls'][0]
    second['id'] = 'second'
    response['tool_calls'].append(second)
    text, _, trace = run([response, finish('informed')])
    assert text == 'informed' and len(calls) == 2
    assert any(call['is_error'] for call in trace['tool_calls'])
    assert trace['completion_refusals'][0]['reason'].startswith('contradictory_completion_requests')


class _WorkerDeath(BaseException):
    """The worker process ends: nothing after this point runs, saves or acknowledges."""


def _after_worker_death(tmp_path, monkeypatch, first, then, *, legacy=False, task_id='author-task', prepare=None,
                        older_observation=False, after_save=None, saved_by_older=None):
    """Attempt 1 answers ``first`` and its worker dies right after the batch's post-batch save. The rolling
    state is frozen as a retry's source (``attach_recovery``) and continued as attempt 2 of ``task_id``
    (the same task, or a new execution id) through the real loop, which answers ``then``. ``legacy`` drops
    the conflict fact from the saved bytes, as a checkpoint written before that fact was carried;
    ``older_observation`` adds the two keys an older body froze in the completion observation;
    ``saved_by_older`` is a whole state an older body saved, continued in place of an attempt 1 of this one."""
    from ouroboros import working_checkpoint as wc
    from ouroboros.task_results import write_task_result
    from tests.test_working_checkpoint import _registry

    asked = []

    def attempt(number, answers, own_id, **facts):
        registry = _registry(tmp_path, monkeypatch, own_id, number)  # a worker's start, with its fitted route
        registry._ctx.is_direct_chat = True
        for key, value in facts.items():
            setattr(registry._ctx, key, value)
        if prepare is not None:
            prepare(registry)
        replies = iter(answers)

        def respond(*_a, **_kw):
            asked.append(number)
            reply = next(replies)
            return (reply() if callable(reply) else reply), 0.0

        monkeypatch.setattr(loop, 'call_llm_with_retry', respond)
        return loop.run_llm_loop([{'role': 'user', 'content': 'Please help'}], registry,
            SimpleNamespace(default_model=lambda: 'test-model'), tmp_path / 'logs',
            lambda text, **_kw: None, queue.Queue(), task_id=own_id, drive_root=tmp_path)

    write_task_result(tmp_path, 'author-task', 'running')
    saved = wc.save_or_log

    def save_then_die(limit_ctx, boundary):
        result = saved(limit_ctx, boundary)
        if boundary == 'post_batch':
            raise _WorkerDeath
        return result

    path = wc.checkpoint_path(tmp_path, 'author-task', 1)
    if saved_by_older is None:
        with monkeypatch.context() as dying:
            dying.setattr(wc, 'save_or_log', save_then_die)
            with pytest.raises(_WorkerDeath):
                attempt(1, first, 'author-task')
        state = wc.read_working(tmp_path, 'author-task', 1)[1]  # the file is a skeleton over CAS parts
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        state = saved_by_older
    if legacy:
        state['delivery'].pop('_completion_conflict', None)
    if older_observation:
        delivery = state['delivery']
        for observation in (delivery['_completion_observation'], delivery['_completion_request']['observation']):
            observation.update(owner_directives=1, evidence_fingerprint='f' * 64)
    if legacy or older_observation or saved_by_older is not None:
        path.write_text(json.dumps(state), encoding='utf-8')  # a whole legacy state: the reader takes both forms
    if after_save is not None:
        after_save()
    task = {'id': 'author-task'}
    assert wc.attach_recovery(tmp_path, task, source_task_id='author-task', from_attempt=1, cause='worker_crash')
    if task_id != 'author-task':
        write_task_result(tmp_path, task_id, 'running')
    text, _usage, trace = attempt(2, then, task_id, working_recovery=task['_working_recovery'])
    return text, trace, asked, state


def _stop_then(sibling, *, answer='Stopped early.'):
    response = finish(answer, action='stop', rationale='The child has not answered.')
    response['tool_calls'].append({'id': 'second', 'type': 'function', 'function': sibling})
    return response


CONTRADICTING_FINISH = {'name': 'finish_task', 'arguments': json.dumps({'action': 'finish', 'answer': 'Finished.'})}
FAILED_READ = {'name': 'chat_history', 'arguments': '{}'}


def _failing_read(registry):
    from ouroboros.tools.tool_result import ToolResult, _publish_tool_result

    registry.override_handler('chat_history', lambda ctx: _publish_tool_result(ctx,
        ToolResult(status='error', code='TOOL_ERROR', text='Read unavailable')))


def test_a_stop_first_conflict_survives_a_same_id_recovery_of_its_post_batch_state(tmp_path, monkeypatch):
    """Map seam 1: ``stop`` then a contradicting ``finish`` in ONE batch, the worker dying after the post-batch
    save and before that batch's request was read. The live loop refuses the pair; the same task continued
    from that state refuses it too, instead of publishing the first stop (the finish-only unread-result
    check never covers a stop)."""
    text, trace, asked, saved = _after_worker_death(
        tmp_path, monkeypatch, [_stop_then(CONTRADICTING_FINISH)], [finish('Informed answer.')])
    assert text == 'Informed answer.' and asked == [1, 2]
    assert trace['completion_refusals'][-1]['reason'].startswith('contradictory_completion_requests')
    assert 'task_completion' not in trace, 'the contradicted stop was never recorded'
    assert saved['working']['boundary'] == 'post_batch'
    assert saved['delivery']['_completion_request']['action'] == 'stop'
    assert saved['delivery']['_completion_conflict'] is True, 'the conflict travels with its unread request'


@pytest.mark.parametrize('sibling, viable', [(FAILED_READ, True), (CONTRADICTING_FINISH, False)])
def test_a_legacy_post_batch_state_keeps_one_valid_stop_and_names_an_ambiguous_one_unknown(
        tmp_path, monkeypatch, sibling, viable):
    """A state saved before the conflict fact was carried proves neither its absence nor its presence.
    The batch's own rows decide only what they can: a stop whose siblings include no failed completion request
    is the one valid request (a failed read is no conflict) and still completes; beside a failed completion
    request it may or may not have been contradicted, so it is held as UNKNOWN for a fresh selection, never
    recorded as a conflict and never published on a guess."""
    text, trace, asked, saved = _after_worker_death(
        tmp_path, monkeypatch, [_stop_then(sibling)], [finish('Informed answer.')], legacy=True,
        prepare=_failing_read)
    assert '_completion_conflict' not in saved['delivery'] and saved['delivery']['_completion_request']
    if viable:
        assert text == 'Stopped early.' and asked == [1]
        assert trace['task_completion']['action'] == 'stop' and not trace.get('completion_refusals')
        return
    assert text == 'Informed answer.' and asked == [1, 2]
    [refusal] = trace['completion_refusals']
    assert refusal['reason'].startswith('completion_conflict_unknown')
    assert 'contradictory' not in refusal['reason'] and 'UNKNOWN' in refusal['reason']


def test_an_observation_saved_with_the_keys_an_older_body_froze_restores_and_decides_the_same(tmp_path, monkeypatch):
    """An older body also froze the owner-row count and the delivery evidence fingerprint in the completion
    observation; no decision read either. Its saved post-batch state restores and the valid stop completes."""
    text, trace, asked, saved = _after_worker_death(
        tmp_path, monkeypatch, [_stop_then(FAILED_READ)], [finish('Informed answer.')], older_observation=True,
        prepare=_failing_read)
    assert {'owner_directives', 'evidence_fingerprint'} <= set(saved['delivery']['_completion_request']['observation'])
    assert text == 'Stopped early.' and asked == [1]
    assert trace['task_completion']['action'] == 'stop' and not trace.get('completion_refusals')


@pytest.mark.parametrize('sample, then', [
    ('finish_with_the_code', []), ('finish_with_a_wrong_code', []),
    ('offered_draft', ['by its hash', 'in full'])])
def test_a_finish_saved_by_the_body_that_asked_for_the_code_ends_with_its_exact_answer(tmp_path, monkeypatch, sample, then):
    """``saved_finishes_e210776aa4a.json`` was written by that body itself, dying after a batch: a finish with the copied
    code, one with a wrong code, and a finish it refused for my human's new words and kept aside as an unselected draft.
    The first two are taken as they are, whatever the copy says. The draft's hash names no kept answer here; the notice
    asks for the complete bytes, which stand in the transcript as the author's own call."""
    saved = json.loads((pathlib.Path(__file__).parent / 'fixtures' / 'saved_finishes_e210776aa4a.json').read_text(
        encoding='utf-8'))[sample]
    answer = 'Saved draft.\nExact bytes: ё  \nEnd.'
    answers = {'by its hash': finish(answer_sha256=hashlib.sha256(answer.encode()).hexdigest()), 'in full': finish(answer)}
    text, trace, asked, _state = _after_worker_death(tmp_path, monkeypatch, None, [answers[way] for way in then],
                                                     saved_by_older=saved)
    assert text == answer and asked == [2] * len(then)
    assert [row['reason'].split(':')[0] for row in trace.get('completion_refusals') or []][-1:] == (
        ['selection_unavailable'] if then else [])
    assert trace['delivery_candidate']['owner_source_current'] is True, 'credited by what its own request carried'


def test_a_new_execution_id_takes_the_answer_bytes_but_no_staged_request(tmp_path, monkeypatch):
    """An idle retry continues the transcript and the retained answer (its bytes and its control episode)
    but no request staged by the attempt it replaces: that stop is never published for the new execution,
    which selects again over the same retained bytes."""
    hold_first_delivery(monkeypatch)
    draft = 'Draft answer.'
    selector = hashlib.sha256(draft.encode()).hexdigest()
    text, trace, asked, saved = _after_worker_death(
        tmp_path, monkeypatch, [{'content': draft}, _stop_then(FAILED_READ, answer='Partial.')],
        [{'content': 'Prose under armed control.'}, finish(answer_sha256=selector)], task_id='author-retry',
        prepare=_failing_read)
    assert saved['delivery_candidate']['full_text'] == draft and saved['delivery']['_completion_request']
    assert text == draft and asked == [1, 1, 2, 2], 'prose is refused: the retained episode came along'
    assert 'task_completion' not in trace and 'completion_refusals' not in trace, 'the old stop never ran here'


def test_unavailable_held_selector_never_reconstructs_a_preview():
    text = 'Whole original response'
    selector = hashlib.sha256(text.encode()).hexdigest()
    assert selected_completion_text({'answer_sha256': selector}, None,
        [{'role': 'assistant', 'content': 'preview'}], selector)[0] is None


def test_observation_precedes_model_response_and_siblings(turn, monkeypatch):
    registry, calls, notes, run = turn
    from ouroboros.loop_messages import owner_source_sha256
    seen = {}
    def response():
        seen.update(registry._ctx._completion_observation)
        # An owner message is observed only on the next Main request, never inferred here.
        registry._ctx._owner_directives.append({'source': 'owner', 'content': 'New requirement'})
        return finish('Answer predating the owner input')
    text, _, trace = run([response, finish('Now considered')])
    assert text == 'Now considered' and len(calls) == 2
    assert seen['owner_source_sha256'] != owner_source_sha256(registry._ctx)
    # The answer is kept with its text and held for one round: nothing is refused.
    assert 'completion_refusals' not in trace and 'Completion held: new words for this work' in str(calls[1])


def test_stop_with_completed_error_sibling_preserves_error_without_more_work(turn):
    registry, calls, notes, run = turn
    from ouroboros.tools.tool_result import ToolResult, _publish_tool_result
    registry.override_handler('chat_history', lambda ctx: _publish_tool_result(ctx,
        ToolResult(status='error', code='TOOL_ERROR', text='Read unavailable')))
    response = finish('Partial answer', action='stop', rationale='Read failed; no complete result.')
    response['tool_calls'].append({'id': 'bad-read', 'type': 'function', 'function': {
        'name': 'chat_history', 'arguments': '{}'}})
    text, _, trace = run([response])
    assert len(calls) == 1 and text == 'Partial answer'
    assert trace['tool_calls'][1]['is_error'] is True
    assert trace['task_completion']['action'] == 'stop'


def test_stop_does_not_require_prospective_wrapup_money(turn, monkeypatch):
    registry, calls, notes, run = turn
    import ouroboros.task_pacing as pacing
    monkeypatch.setattr(pacing, 'wrapup_reservation_fits', lambda **kw: pytest.fail('no new call to reserve'))
    text, _, trace = run([finish('Partial', action='stop', rationale='Not finished.')])
    assert text == 'Partial' and len(calls) == 1 and trace['task_completion']['action'] == 'stop'


def test_failed_completion_remains_visible_work(turn):
    registry, calls, notes, run = turn
    text, _, trace = run([finish('', action='stop'), {'content': 'Ordinary final after invalid call.'}])
    assert trace['tool_calls'][0]['is_error'] is True
    assert len(calls) == 2 and text == 'Ordinary final after invalid call.'


def test_reply_later_is_consumed_once_then_a_hold_needs_new_selection(turn, monkeypatch):
    from tests.test_presence_completion import _call
    from ouroboros.presence_authority import presence_ceiling_payload
    from tests.test_presence_runner import _admission
    registry, calls, notes, run = turn
    registry._ctx.task_contract = {'capability_ceiling': presence_ceiling_payload(_admission().capability_ceiling)}
    from tests.presence_legacy_helpers import register_legacy_completion
    register_legacy_completion(registry)
    checked = hold_first_delivery(monkeypatch)
    text, _, _ = run([_call('message', ''), {'content': 'Chosen reply-later'},
        {'content': 'Interim, unselected'}, _call('message', 'Deliberately selected')])
    assert text == 'Deliberately selected' and checked == ['Chosen reply-later', 'Deliberately selected']
    assert len(calls) == 4


def test_owner_hard_stop_keeps_selected_bytes_and_zero_spend(turn, tmp_path):
    from ouroboros.owner_mailbox import KIND_FINALIZE_NOW, write_owner_message
    from ouroboros.tools.control_runtime import _finish_task
    from supervisor.owner_stop import REASON_OWNER_STOPPED_DIRECT_TURN
    registry, calls, notes, run = turn
    def stop(ctx, **kw):
        result = _finish_task(ctx, **kw)
        write_owner_message(tmp_path, REASON_OWNER_STOPPED_DIRECT_TURN, 'author-task', kind=KIND_FINALIZE_NOW)
        return result
    registry.override_handler('finish_task', stop)
    text, usage, trace = run([finish('Selected partial', action='stop', rationale='Unfinished')])
    assert text == 'Selected partial' and len(calls) == 1
    assert usage['reason_code'] == 'owner_requested_finalization'
    assert registry._ctx._skip_post_task_synthesis is True


def test_completion_does_not_reset_skill_or_nanny_work_baselines(turn, monkeypatch):
    from ouroboros.nanny_pacing import note_nanny_delegate_activity
    from ouroboros.tools.control_runtime import _finish_task
    registry, calls, notes, run = turn
    original = {'round': 1, 'cost': 2.0}
    def completion(ctx, **kw):
        ctx._skill_finalization_injected = True
        ctx._nanny_route_dispatched = True
        ctx._nanny_delegate_baseline = dict(original)
        note_nanny_delegate_activity(ctx, 3, {'cost': 4.0}, finish('x')['tool_calls'])
        return _finish_task(ctx, **kw)
    registry.override_handler('finish_task', completion)
    text, usage, trace = run([finish('Stopped', action='stop', rationale='Owner grant is still missing')])
    assert registry._ctx._skill_finalization_injected is True
    assert registry._ctx._nanny_delegate_baseline == original
    assert registry._ctx._nanny_metered_progress == {'round': 3, 'cost': 4.0}


def test_child_stop_never_seals_the_parent_root(turn):
    registry, calls, notes, run = turn
    registry._ctx.parent_task_id = 'parent'
    registry._ctx.root_task_id = 'parent'
    registry._ctx.task_metadata = {'parent_task_id': 'parent', 'root_task_id': 'parent', 'delegation_role': 'subagent'}
    registry._ctx.begin_acceptance_fence = lambda **kw: pytest.fail('child sealed its parent')
    text, _, trace = run([finish('Partial child', action='stop', rationale='Not finished')])
    assert text == 'Partial child' and len(calls) == 1
    assert trace['task_completion']['action'] == 'stop'


@pytest.mark.parametrize('refusal', ['unseen_work', 'missing_answer'])
def test_refused_completion_keeps_the_retained_answer_unselected(tmp_path, refusal):
    from ouroboros.loop_delivery import completion_observation, consume_completion_request
    from ouroboros.tools.control_runtime import _finish_task
    from tests.test_acceptance_preparation_loop import _delivery_ctx

    trace = {'tool_calls': [], 'reasoning_notes': []}
    registry, ctx = _delivery_ctx(tmp_path, trace)
    candidate = loop._replace_delivery_candidate(registry, ctx, trace, 'Retained work', control='candidate')
    registry._ctx._completion_observation = completion_observation(registry._ctx, trace)
    _finish_task(registry._ctx, action='finish', rationale='The retained work answers the request.',
        answer_sha256='unavailable' if refusal == 'missing_answer' else candidate.content_sha256)
    if refusal == 'unseen_work':
        trace['tool_calls'].append({'tool': 'chat_history', 'result': 'New result', 'is_error': False})
    assert consume_completion_request(registry, ctx, trace) is False
    assert trace['completion_refusals']
    assert not getattr(registry._ctx, '_completion_selected', None)
    assert registry._ctx._delivery_candidate.full_text == 'Retained work'
    assert registry._ctx._delivery_candidate.acceptance_binding['authoritative'] is False


# --- #4469: an answer held for words that reached the work is the kept one, selectable by its hash after reading them ---

def _stage(registry, trace, *, observe=True, **arguments):
    """Observe like a Main request, then stage one finish_task of its reply (``observe=False``: of the reply before)."""
    from ouroboros.loop_delivery import completion_observation
    from ouroboros.tools.control_runtime import _finish_task

    if observe:
        registry._ctx._completion_observation = completion_observation(registry._ctx, trace)
    return _finish_task(registry._ctx, action='finish', **arguments)


def _new_input(registry, tmp_path, mail):
    """Use the ordinary typed producers against this test's own mailbox."""
    from ouroboros.owner_mailbox import write_owner_message, write_task_message

    task_id = registry._ctx.task_id
    if mail == 'owner':
        words = 'Spruce is the name for the next example.'
        assert write_owner_message(tmp_path, words, task_id)
    else:
        words = 'Juniper is the name for the next example.'
        assert write_task_message(tmp_path, words, task_id, source_task_id='fixture-ancestor', provenance='ancestor_task')
    return words


def _quiz_input(registry, tmp_path, *, comment="", option_index=1, quiz_id="q-draft"):
    """One typed quiz answer in the mailbox: the ordinary snapshot shape ``question_answers`` writes."""
    from ouroboros.owner_mailbox import KIND_QUIZ_ANSWER, write_owner_message
    from ouroboros.owner_quiz import quiz_answer_frame

    block = {
        "quiz_id": quiz_id, "question": "Which name?", "options": ["Spruce", "Juniper"],
        "state": "answered", "asked_at": "2026-12-04T00:00:00+00:00",
        "answered_at": "2026-12-04T00:00:01+00:00",
        **({"answered_index": option_index} if option_index is not None else {}),
        **({"comment": comment} if comment.strip() else {}),
    }
    frame = quiz_answer_frame(block, option_index, comment, asker="asker", reader=registry._ctx.task_id)
    assert write_owner_message(
        tmp_path, frame, registry._ctx.task_id, msg_id=f"quiz_answer:asker:{quiz_id}",
        kind=KIND_QUIZ_ANSWER,
        quiz_delivery={"task_id": "asker", "quiz_id": quiz_id, "canonical_root": str(tmp_path),
                       "answer_snapshot": block})
    return block


def _read_new_input(registry, ctx):
    """Use the normal reader, including provenance and transcript."""
    live = registry._ctx
    loop._drain_incoming_messages(ctx.messages, queue.Queue(), ctx.drive_root, ctx.task_id, None,
                                 getattr(live, '_loop_mailbox_seen_ids', set()), owner_ctx=live)


@pytest.mark.parametrize('arrival', ['control', 'words', 'press'])
def test_what_waits_unread_never_refuses_the_selection_it_only_stays_unread(tmp_path, arrival):
    """The whole answer is kept as the selected one whatever waits unread: the next drain reads it and holds the answer
    where it must be read first. Nothing asks the model to select again for a fact only the host knows."""
    from ouroboros.loop_delivery import consume_completion_request
    from ouroboros.loop_messages import _pending_owner_input_kinds, owner_source_sha256
    from ouroboros.owner_mailbox import KIND_OWNER_MODEL, write_owner_message
    from tests.test_acceptance_preparation_loop import _delivery_ctx

    trace = {'tool_calls': [], 'reasoning_notes': []}
    registry, ctx = _delivery_ctx(tmp_path, trace)
    _stage(registry, trace, answer='Prepared answer')
    if arrival == 'control':
        assert write_owner_message(tmp_path, 'model control', ctx.task_id, kind=KIND_OWNER_MODEL)
    elif arrival == 'words':
        _new_input(registry, tmp_path, 'owner')
    else:
        _quiz_input(registry, tmp_path)
    assert consume_completion_request(registry, ctx, trace) is True
    assert registry._ctx._delivery_candidate.full_text == 'Prepared answer' and 'completion_refusals' not in trace
    assert _pending_owner_input_kinds(registry._ctx), 'read by nobody yet'
    assert registry._ctx._acceptance_ack_source_sha256 == owner_source_sha256(registry._ctx)
    _read_new_input(registry, ctx)
    assert loop._owner_generation_changed(registry._ctx) is (arrival != 'control')


@pytest.mark.parametrize('mail', ['owner', 'ancestor', 'press'])
@pytest.mark.parametrize('kept', [False, True], ids=['first', 'over-a-kept-answer'])
def test_a_loop_selects_the_held_answer_by_hash_after_reading_new_mail(turn, tmp_path, monkeypatch, mail, kept):
    """Words that come while the finish is generated: the answer is kept, one round reads them, and naming the kept
    answer's hash alone delivers it, also where it replaced an earlier kept answer. No code is shown to the model or
    asked of it."""
    registry, calls, notes, run = turn
    answer = 'Answer predating the new input.\nExact bytes: ё.  \nEnd.'
    sha = hashlib.sha256(answer.encode()).hexdigest()
    written, read = [], []

    def response():
        if mail == 'press':
            _quiz_input(registry, tmp_path)
            written.append('Juniper')
        else:
            written.append(_new_input(registry, tmp_path, mail))
        return finish(answer)

    def reconsider():
        assert any(written[0] in str(row.get('content')) for row in calls[-1])
        assert registry._ctx._delivery_candidate.full_text == answer and not registry._ctx._completion_selected
        sent = json.dumps(calls[-1], ensure_ascii=False)
        assert sha in sent and registry._ctx._completion_observation['owner_source_sha256'] not in sent
        assert sent.count('Completion held: new words for this work arrived') == 1, 'one hold, said once'
        assert sent.count(f'The complete answer is retained as {sha}') == 1
        read.append(registry._ctx._completion_observation['owner_source_sha256'])
        return finish(answer_sha256=sha)

    if kept:
        hold_first_delivery(monkeypatch)
    text, _, trace = run([*([{'content': 'An earlier kept answer.'}] if kept else []), response, reconsider])
    assert len(calls) == 2 + kept and 'completion_refusals' not in trace
    assert text == answer and answer not in notes, 'a held answer is not shown before it is chosen'
    assert not loop._owner_generation_changed(registry._ctx)
    published = trace['delivery_candidate']
    assert published['owner_source_current'] is True and published['owner_source_sha256'] == read[0], 'its own record says so'


def test_first_silent_draft_is_not_published_when_a_new_owner_reply_is_owed(turn, tmp_path):
    registry, calls, notes, run = turn
    draft = 'Private first answer, not for progress or delivery.'
    sha = hashlib.sha256(draft.encode()).hexdigest()
    reply = 'I have read your new request.'
    written = []

    def first():
        # This test begins after a live reply already satisfied the owner at revision zero (no external send).
        registry._ctx._owner_reply_revision = 0
        written.append(_new_input(registry, tmp_path, 'owner'))
        return finish(draft, silent=True)

    def held():
        kept = registry._ctx._delivery_candidate
        assert (kept.full_text, kept.quiet) == (draft, True) and not registry._ctx._completion_selected

    def second():
        held()
        assert any(written[0] in str(row.get('content')) for row in calls[-1])
        assert any(sha in str(row.get('content')) for row in calls[-1])
        return finish(answer_sha256=sha, silent=True)

    def third():
        held()
        return finish(reply)

    text, usage, trace = run([first, second, third])
    assert text == reply and not usage.get('wake_silent') and len(calls) == 3
    assert [item['reason'].split(':')[0].split()[0] for item in trace['completion_refusals']] == ['owner_reply_owed']
    assert not any(draft in note for note in notes) and not trace.get('displaced_answer')


@pytest.mark.parametrize('action, silent', [('finish', False), ('finish', True), ('stop', False)])
def test_a_saved_finish_is_taken_first_and_held_for_words_the_restart_brought(tmp_path, monkeypatch, action, silent):
    """The worker died after its batch was saved and before its finish was taken, and my human wrote meanwhile. The
    answer is kept first, as the live batch would have kept it; one round reads the words; the author then names the
    kept answer's hash. The selection made after reading decides its silence and whether the work stops."""
    from ouroboros.owner_mailbox import write_owner_message

    monkeypatch.setenv('OUROBOROS_TASK_REVIEW_MODE', 'off')
    draft = 'Draft ё\nExact spacing  \nEnd.'
    sha = hashlib.sha256(draft.encode()).hexdigest()
    ctxs = []
    words = 'Read this clarification before finishing.'

    def prepare(registry):
        ctxs.append(registry._ctx)

    def first():
        if silent:
            ctxs[-1]._owner_reply_revision = 0  # a prior live reply in this initialized turn
        return finish(draft, action=action, silent=silent, **({'rationale': 'Unfinished.'} if action == 'stop' else {}))

    def after_save():
        assert write_owner_message(tmp_path, words, 'author-task')

    def choose():
        live = ctxs[-1]
        content = json.dumps(live.messages, ensure_ascii=False)
        assert words in content and f'It is kept as answer_sha256={sha}' in content
        assert live._delivery_candidate.owes_no_selection and not live._delivery_control_required, 'plain prose will do'
        assert content.index(words) < content.index('new words for this work arrived after this answer was prepared (shown above)')
        assert live._completion_request is None and live._completion_selected is None
        assert (live._delivery_candidate.full_text, live._delivery_candidate.quiet) == (draft, silent)
        return finish(answer_sha256=sha)

    text, trace, asked, state = _after_worker_death(
        tmp_path, monkeypatch, [first], [choose], prepare=prepare, after_save=after_save)
    assert state['delivery']['_completion_request']['answer'] == draft
    assert bool(state['delivery']['_completion_request'].get('wake_silent')) is silent
    assert text == draft and asked == [1, 2] and 'task_completion' not in trace
    assert trace['delivery_candidate']['content_sha256'] == sha and 'displaced_answer' not in trace


def _notice(*, line=FACTS_NOTED_LINE, scheduled_prose=False, **fields):
    selected = {"source": "finish_task", "action": "finish", "answer": "Report.", **fields}
    candidate = DeliveryCandidate("Report.", hashlib.sha256(b"Report.").hexdigest(), 1, 0, "", {},
                                  quiet=scheduled_prose or selected.get("wake_silent", False))
    ctx = SimpleNamespace(_delivery_candidate=candidate, _completion_selected=selected)
    if scheduled_prose:
        ctx._completion_selected = None
        ctx.task_metadata = {"presence": {}, "schedule_occurrence": {}}
        ctx.task_contract = {"capability_ceiling": {}}
    turn, trace = SimpleNamespace(messages=[]), {}
    note_delivery_facts(SimpleNamespace(_ctx=ctx), turn, trace, line=line)
    assert trace["delivery_candidate"]["finalization_control"] == FACTS_NOTED_CONTROL
    assert not ctx._delivery_control_required
    return [row["content"] for row in turn.messages]


@pytest.mark.parametrize("fields, names", [
    ({"wake_summary": "Sent the report.", "told": ["#123456789abc"]}, {"summary", "told"}),
    ({"wake_summary": "Read the replies.", "fold_read": True, "wake_silent": True}, {"summary", "fold_read"}),
    ({"about_work_task_id": "report-task"}, {"about_work"}),
    ({"swarm_comparison": "A helper caught a missing row."}, {"swarm_comparison"}),
], ids=["settled-messages", "quiet-fold", "work-link", "comparison"])
def test_notice_names_only_the_fields_to_restate(fields, names):
    [notice] = _notice(**fields)
    assert notice.startswith("[SYSTEM NOTICE]\n")
    parameters = {"summary", "told", "fold_read", "about_work", "swarm_comparison"}
    assert parameters.intersection(re.findall(r"\w+", notice)) == names
    assert all(value not in notice for value in fields.values() if isinstance(value, str))
    assert all(code not in notice for code in fields.get("told", []))
    assert FACTS_NOTED_LINE not in notice
    quiet = fields.get("wake_silent", False)
    assert (FACTS_NOTED_QUIET in notice) == quiet
    assert ("silent=true" in notice) == quiet


@pytest.mark.parametrize("fixed", ["action", "summary", "told"])
def test_notice_omits_told_when_the_ceiling_fixes_part_of_the_finish(monkeypatch, fixed):
    monkeypatch.setattr("ouroboros.loop_completion_schema.fixed_arguments",
                        lambda ctx, tool, names: [fixed] if fixed in names else [])
    [notice] = _notice(wake_summary="Sent the report.", told=["#123456789abc"])
    assert "summary" in notice and "told" not in notice


@pytest.mark.parametrize("fields", [
    {"swarm_comparison": " \n\t"},
    {"wake_silent": True},
    {"rationale": "I accept the review findings."},
], ids=["blank-comparison", "bare-silence", "review-decision"])
def test_handback_without_finish_fields_keeps_the_original_notice(fields):
    assert _notice(**fields) == [FACTS_NOTED_LINE + (FACTS_NOTED_QUIET if fields.get("wake_silent") else "")]


def test_older_schedule_never_offers_finish_task():
    assert _notice(source="presence_finish", wake_silent=True) == [FACTS_NOTED_LINE]
    assert _notice(scheduled_prose=True) == [FACTS_NOTED_LINE]


def test_record_note_only_needs_a_notice_for_fields():
    assert _notice(line="") == []
    [notice] = _notice(line="", wake_summary="Draft saved.")
    assert notice == notice.lstrip() and "summary" in notice and FACTS_NOTED_LINE not in notice


def test_record_note_returns_stop_fields_but_the_reason_is_already_recorded():
    stop = {"action": "stop", "rationale": "Time ran out."}
    assert _notice(line="", **stop) == []
    [notice] = _notice(line="", **stop, wake_summary="Draft only.", fold_read=True)
    assert "summary" in notice and "fold_read" in notice and "finish_task" in notice
    assert "Draft only." not in notice and stop["rationale"] not in notice
    assert "action=finish" in notice
    assert "action=stop" in notice and "rationale" in notice
