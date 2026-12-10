"""Author completion is explicit after a hold, with exact bytes and observed work."""
import hashlib
import json
import queue
from types import SimpleNamespace

import pytest

import ouroboros.loop as loop
from ouroboros.loop_delivery import selected_completion_text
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
                        older_observation=False, after_save=None):
    """Attempt 1 answers ``first`` and its worker dies right after the batch's post-batch save. The rolling
    state is frozen as a retry's source (``attach_recovery``) and continued as attempt 2 of ``task_id``
    (the same task, or a new execution id) through the real loop, which answers ``then``. ``legacy`` drops
    the conflict fact from the saved bytes, as a checkpoint written before that fact was carried;
    ``older_observation`` adds the two keys an older body froze in the completion observation."""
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

    with monkeypatch.context() as dying:
        dying.setattr(wc, 'save_or_log', save_then_die)
        with pytest.raises(_WorkerDeath):
            attempt(1, first, 'author-task')
    path = wc.checkpoint_path(tmp_path, 'author-task', 1)
    state = wc.read_working(tmp_path, 'author-task', 1)[1]  # the file is a skeleton over CAS parts
    if legacy:
        state['delivery'].pop('_completion_conflict', None)
    if older_observation:
        delivery = state['delivery']
        for observation in (delivery['_completion_observation'], delivery['_completion_request']['observation']):
            observation.update(owner_directives=1, evidence_fingerprint='f' * 64)
    if legacy or older_observation:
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
    assert trace['completion_refusals'][0]['reason'].startswith('owner_input_changed')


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


@pytest.mark.parametrize('refusal', ['unseen_work', 'invalid_subject', 'new_owner'])
def test_refused_completion_keeps_the_retained_answer_unselected(tmp_path, refusal):
    from ouroboros.loop_delivery import completion_observation, consume_completion_request
    from ouroboros.loop_messages import capture_acceptance_observation
    from ouroboros.tools.control_runtime import _finish_task
    from tests.test_acceptance_preparation_loop import _delivery_ctx

    trace = {'tool_calls': [], 'reasoning_notes': []}
    registry, ctx = _delivery_ctx(tmp_path, trace)
    candidate = loop._replace_delivery_candidate(registry, ctx, trace, 'Retained work', control='candidate')
    observed = capture_acceptance_observation(registry._ctx, trace, None)
    registry._ctx._completion_observation = completion_observation(registry._ctx, trace)
    _finish_task(registry._ctx, action='finish', rationale='The retained work answers the request.',
        answer_sha256='unavailable' if refusal == 'missing_answer' else candidate.content_sha256,
        acceptance_subject={'owner_source_sha256': 'wrong' if refusal == 'invalid_subject'
                            else observed['owner_source_sha256']})
    if refusal == 'unseen_work':
        trace['tool_calls'].append({'tool': 'chat_history', 'result': 'New result', 'is_error': False})
    elif refusal == 'new_owner':
        registry._ctx._owner_directives = [{'source': 'owner', 'content': 'A new requirement'}]
    assert consume_completion_request(registry, ctx, trace) is False
    assert trace['completion_refusals']
    assert not getattr(registry._ctx, '_completion_selected', None)
    assert registry._ctx._delivery_candidate.full_text == 'Retained work'
    assert registry._ctx._delivery_candidate.acceptance_binding['authoritative'] is False


# --- #4469: the whole answer a call offered, held for new owner-authority input, stays selectable by its hash ------

def _stage(registry, trace, *, observe=True, **arguments):
    """Observe like a Main request, then stage one finish_task with that observation's exact owner source."""
    from ouroboros.loop_delivery import completion_observation
    from ouroboros.loop_messages import capture_acceptance_observation
    from ouroboros.tools.control_runtime import _finish_task

    observed = (capture_acceptance_observation(registry._ctx, trace, None) if observe
                else registry._ctx._acceptance_observation)
    registry._ctx._completion_observation = completion_observation(registry._ctx, trace)
    subject = arguments.pop('acceptance_subject', {'owner_source_sha256': observed['owner_source_sha256']})
    return _finish_task(registry._ctx, action='finish', acceptance_subject=subject, **arguments)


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


def _held_notice(ctx):
    return next(row['content'] for row in reversed(ctx.messages) if 'Completion held' in str(row.get('content')))


def _held_offer(tmp_path, mail, *, retained=None, quiet=False, answer='Prepared answer', consume_after='stage'):
    from ouroboros.loop_delivery import consume_completion_request
    from ouroboros.loop_messages import capture_acceptance_observation
    from tests.test_acceptance_preparation_loop import _delivery_ctx

    trace = {'tool_calls': [], 'reasoning_notes': []}
    registry, ctx = _delivery_ctx(tmp_path, trace)
    if retained is not None:
        loop._replace_delivery_candidate(registry, ctx, trace, retained, control='candidate').quiet = quiet
    if consume_after == 'observe':  # words reach the corpus after the model read, before the tool batch's observation
        capture_acceptance_observation(registry._ctx, trace)
        words = _new_input(registry, tmp_path, mail)
        _read_new_input(registry, ctx)
        assert 'completion_requested' in _stage(registry, trace, answer=answer, observe=False)
    else:
        assert 'completion_requested' in _stage(registry, trace, answer=answer)
        words = _new_input(registry, tmp_path, mail)
        if mail == 'owner':
            _read_new_input(registry, ctx)
    assert consume_completion_request(registry, ctx, trace) is False
    return registry, ctx, trace, words


@pytest.mark.parametrize('comment, held', [('Use the spruce example.', True), ('', False)])
def test_a_pending_quiz_answer_holds_the_draft_only_for_its_words(tmp_path, comment, held):
    """A quiz answer's kind alone cannot tell a comment from a bare press: the typed snapshot does.

    The comment is new owner words, so the held draft stays selectable by its hash. A bare press is an act on
    the asker's label, not new words, so the completion is still held (the press must be read) but the draft
    is not offered as if the owner had written it.
    """
    from ouroboros.loop_delivery import consume_completion_request
    from tests.test_acceptance_preparation_loop import _delivery_ctx

    trace = {'tool_calls': [], 'reasoning_notes': []}
    registry, ctx = _delivery_ctx(tmp_path, trace)
    assert 'completion_requested' in _stage(registry, trace, answer='Prepared answer')
    _quiz_input(registry, tmp_path, comment=comment)
    assert consume_completion_request(registry, ctx, trace) is False
    assert trace['completion_refusals'][0]['reason'].startswith('owner_input_unread')
    assert bool(getattr(registry._ctx, '_completion_offered', None)) is held


@pytest.mark.parametrize('comment, held', [('Use the spruce example.', True), ('', False)])
def test_a_drained_quiz_answer_holds_the_draft_only_for_its_words(tmp_path, comment, held):
    """The same distinction after the drain: the corpus row's typed source decides, not the frame text."""
    from ouroboros.loop_delivery import consume_completion_request
    from tests.test_acceptance_preparation_loop import _delivery_ctx

    trace = {'tool_calls': [], 'reasoning_notes': []}
    registry, ctx = _delivery_ctx(tmp_path, trace)
    assert 'completion_requested' in _stage(registry, trace, answer='Prepared answer')
    _quiz_input(registry, tmp_path, comment=comment)
    _read_new_input(registry, ctx)
    assert consume_completion_request(registry, ctx, trace) is False
    assert trace['completion_refusals'][0]['reason'].startswith('owner_input_changed')
    assert bool(getattr(registry._ctx, '_completion_offered', None)) is held


@pytest.mark.parametrize('comment, held', [('Use the spruce example.', True), ('', False)])
def test_a_quiz_answer_read_before_the_batch_observation_holds_only_its_words(tmp_path, comment, held):
    """The third ordering: the answer reached the corpus before the batch observation was taken."""
    from ouroboros.loop_delivery import consume_completion_request
    from ouroboros.loop_messages import capture_acceptance_observation
    from tests.test_acceptance_preparation_loop import _delivery_ctx

    trace = {'tool_calls': [], 'reasoning_notes': []}
    registry, ctx = _delivery_ctx(tmp_path, trace)
    capture_acceptance_observation(registry._ctx, trace)
    _quiz_input(registry, tmp_path, comment=comment)
    _read_new_input(registry, ctx)
    assert 'completion_requested' in _stage(registry, trace, answer='Prepared answer', observe=False)
    assert consume_completion_request(registry, ctx, trace) is False
    assert trace['completion_refusals'][0]['reason'].startswith('owner_source_changed')
    assert bool(getattr(registry._ctx, '_completion_offered', None)) is held


@pytest.mark.parametrize('mail, cause, consume_after', [('owner', 'owner_input_changed', 'stage'),
    ('ancestor', 'owner_input_unread', 'stage'), ('owner', 'owner_source_changed', 'observe')])
def test_an_answer_held_for_new_input_is_selected_only_by_a_later_explicit_hash(tmp_path, mail, cause, consume_after):
    from ouroboros.delivery_facts import DISPLACED_ANSWER_KEY
    from ouroboros.loop_delivery import consume_completion_request

    sha = hashlib.sha256(b'Prepared answer').hexdigest()
    registry, ctx, trace, words = _held_offer(tmp_path, mail, consume_after=consume_after)
    assert trace['completion_refusals'][0]['reason'].startswith(cause)
    # No send wrote it here (no call's route on record), so a later choice delivers these words as written.
    offered = {'answer_sha256': sha, 'answer': 'Prepared answer', 'refusal': cause, 'author': {}}
    assert registry._ctx._completion_offered == offered
    assert f'kept unselected as answer_sha256={sha}' in _held_notice(ctx)
    assert getattr(registry._ctx, '_delivery_candidate', None) is None
    assert not getattr(registry._ctx, '_completion_selected', None), 'nothing selected'
    assert DISPLACED_ANSWER_KEY not in trace, 'unselected words are never shown'
    _read_new_input(registry, ctx)
    assert any(words in str(row.get('content')) for row in ctx.messages)
    _stage(registry, trace, answer_sha256=sha, acceptance_subject=None)
    assert consume_completion_request(registry, ctx, trace) is False
    assert trace['completion_refusals'][-1]['reason'].startswith('selection_requires_source')
    _stage(registry, trace, answer_sha256='0' * 64)
    assert consume_completion_request(registry, ctx, trace) is False
    assert trace['completion_refusals'][-1]['reason'].startswith('selection_unavailable')
    assert registry._ctx._completion_offered['answer_sha256'] == sha, 'a wrong hash keeps the offer'
    _stage(registry, trace, answer_sha256=sha)
    assert consume_completion_request(registry, ctx, trace) is True
    candidate = registry._ctx._delivery_candidate
    assert (candidate.full_text, candidate.finalization_control, candidate.quiet) == ('Prepared answer', 'selected', False)
    assert registry._ctx._completion_offered is None and registry._ctx._completion_selected['answer_sha256'] == sha


@pytest.mark.parametrize('choice', ['retained', 'offered', 'collision'])
def test_a_held_offer_leaves_the_retained_candidate_and_its_silence(tmp_path, choice):
    from ouroboros.delivery_facts import DISPLACED_ANSWER_KEY
    from ouroboros.loop_delivery import consume_completion_request

    retained_text = 'Prepared answer' if choice == 'collision' else 'Retained work'
    registry, ctx, trace, _ = _held_offer(tmp_path, 'owner', retained=retained_text, quiet=True)
    retained = registry._ctx._delivery_candidate
    assert (retained.full_text, retained.revision, retained.quiet) == (retained_text, 1, True)
    assert any(retained.content_sha256 in str(row.get('content')) for row in ctx.messages), 'still offered'
    assert DISPLACED_ANSWER_KEY not in trace
    offered = registry._ctx._completion_offered['answer_sha256']
    if choice == 'collision':
        assert offered == retained.content_sha256
        _stage(registry, trace, answer_sha256=offered, acceptance_subject=None)
        assert consume_completion_request(registry, ctx, trace) is False
        assert trace['completion_refusals'][-1]['reason'].startswith('selection_requires_source')
    _stage(registry, trace, answer_sha256=retained.content_sha256 if choice == 'retained' else offered)
    assert consume_completion_request(registry, ctx, trace) is True
    selected = registry._ctx._delivery_candidate
    assert selected.full_text == (
        retained_text if choice == 'retained' else 'Prepared answer')
    if choice != 'collision':
        assert (selected is retained) is (choice == 'retained')
    assert selected.quiet is False, 'the selection decides silence'
    assert registry._ctx._completion_offered is None


def test_only_a_whole_answer_of_the_held_call_is_offered(tmp_path):
    """A selection by hash offers nothing new; another cause, a contradictory batch and a malformed subject beside
    new ancestor mail keep no draft; a later held selection keeps the earlier offer unchanged."""
    from ouroboros.loop_delivery import consume_completion_request
    from ouroboros.owner_mailbox import KIND_OWNER_MODEL, KIND_QUIZ_CLOSED, write_owner_message
    from tests.test_acceptance_preparation_loop import _delivery_ctx

    registry, ctx, trace, _ = _held_offer(tmp_path, 'owner', retained='Retained work')
    earlier = dict(registry._ctx._completion_offered)
    _stage(registry, trace, answer_sha256=registry._ctx._delivery_candidate.content_sha256)
    _new_input(registry, tmp_path, 'owner')
    _read_new_input(registry, ctx)
    assert consume_completion_request(registry, ctx, trace) is False
    assert 'kept unselected' not in _held_notice(ctx) and registry._ctx._completion_offered == earlier
    for case in ('unseen_work', 'conflict', 'malformed_subject', 'queue_fence', 'control_only', 'closure_notice'):
        trace = {'tool_calls': [], 'reasoning_notes': []}
        registry, ctx = _delivery_ctx(tmp_path / case, trace)
        if case == 'queue_fence':
            registry._ctx._task_acceptance_fence_token = 'original-fence'
        if case == 'malformed_subject':
            _stage(registry, trace, answer='Draft', acceptance_subject={'owner_source_sha256': 'x', 'extra': 1})
            _new_input(registry, tmp_path / case, 'ancestor')
        else:
            _stage(registry, trace, answer='Draft')
            if case == 'unseen_work':
                trace['tool_calls'].append({'tool': 'chat_history', 'result': 'New result', 'is_error': False})
            elif case == 'conflict':
                assert 'COMPLETION_CONFLICT' in _stage(registry, trace, answer='Another draft')
                _new_input(registry, tmp_path / case, 'owner')
                _read_new_input(registry, ctx)
            elif case == 'queue_fence':
                registry._ctx._task_acceptance_fence_token = 'replacement-fence'
            elif case == 'control_only':
                assert write_owner_message(ctx.drive_root, 'model control', ctx.task_id, kind=KIND_OWNER_MODEL)
            elif case == 'closure_notice':
                assert write_owner_message(ctx.drive_root, 'An old question closed.', ctx.task_id, kind=KIND_QUIZ_CLOSED)
                _read_new_input(registry, ctx)
        assert consume_completion_request(registry, ctx, trace) is False, case
        if case in {'queue_fence', 'control_only', 'closure_notice'}:
            reason = {'queue_fence': 'queue_generation_changed', 'control_only': 'owner_input_unread',
                      'closure_notice': 'owner_input_changed'}[case]
            assert trace['completion_refusals'][-1]['reason'].startswith(reason)
        assert not getattr(registry._ctx, '_completion_offered', None), case
        assert 'kept unselected' not in _held_notice(ctx), case


@pytest.mark.parametrize('same_id', [True, False])
def test_a_held_offer_rides_only_a_same_id_continuation(tmp_path, same_id):
    from ouroboros.loop_delivery import consume_completion_request
    from ouroboros.owner_wait import continuation_state, restore_continuation_state
    from tests.test_acceptance_preparation_loop import _delivery_ctx

    registry, ctx, trace, _ = _held_offer(tmp_path, 'owner')
    state = json.loads(json.dumps(continuation_state(registry._ctx, ctx.messages, trace, {}, 1, [], set())))
    trace = {'tool_calls': [], 'reasoning_notes': []}
    registry, ctx = _delivery_ctx(tmp_path, trace)
    if not same_id:
        registry._ctx.task_id = ctx.task_id = 'another-execution'
    restore_continuation_state(registry, state, ctx.messages, trace, {}, set())
    _stage(registry, trace, answer_sha256=hashlib.sha256(b'Prepared answer').hexdigest())
    assert consume_completion_request(registry, ctx, trace) is same_id
    if same_id:
        assert registry._ctx._delivery_candidate.full_text == 'Prepared answer'
    else:
        assert trace['completion_refusals'][-1]['reason'].startswith('selection_unavailable')


@pytest.mark.parametrize('mail', ['owner', 'ancestor'])
def test_a_loop_selects_the_held_first_answer_by_hash_after_reading_new_mail(turn, tmp_path, mail):
    registry, calls, notes, run = turn
    first = 'Answer predating the new input.\nExact bytes: ё.  \nEnd.'
    sha = hashlib.sha256(first.encode()).hexdigest()
    written = []

    def subject():
        return {'owner_source_sha256': registry._ctx._acceptance_observation['owner_source_sha256']}

    def response():
        previous = subject()
        written.append(_new_input(registry, tmp_path, mail))
        return finish(first, acceptance_subject=previous)

    def reconsider():
        assert any(written[0] in str(row.get('content')) for row in calls[-1])
        assert registry._ctx._delivery_candidate is None and not registry._ctx._completion_selected
        observed = next(row['content'] for row in reversed(calls[-1])
                        if str(row.get('content', '')).startswith('[ACCEPTANCE_SUBJECT_OBSERVATION]\n'))
        assert f'unselected draft answer_sha256={sha}' in observed
        assert 'set acceptance_subject.owner_source_sha256' in observed
        fresh = json.loads(observed.splitlines()[1])['owner_source_sha256']
        assert fresh == subject()['owner_source_sha256']
        return finish(answer_sha256=sha, acceptance_subject={'owner_source_sha256': fresh})

    # The unmodified baseline refuses the same hash and needs the full bytes on its third model call.
    text, _, trace = run([response, reconsider, lambda: finish(first, acceptance_subject=subject())])
    refusals = [item['reason'].split()[0].rstrip(':') for item in trace['completion_refusals']]
    assert (len(calls), refusals) == (2, ['owner_input_unread'])
    assert text == first and first not in notes and not trace.get('displaced_answer')
    assert any(f'kept unselected as answer_sha256={sha}' in str(row.get('content')) for row in calls[1])


@pytest.mark.parametrize('drained', [False, True])
def test_first_silent_draft_is_not_published_when_a_new_owner_reply_is_owed(turn, tmp_path, drained):
    registry, calls, notes, run = turn
    draft = 'Private first answer, not for progress or delivery.'
    sha = hashlib.sha256(draft.encode()).hexdigest()
    reply = 'I have read your new request.'
    written = []

    def request(**kwargs):
        return finish(acceptance_subject={'owner_source_sha256':
                      registry._ctx._acceptance_observation['owner_source_sha256']}, **kwargs)

    def first():
        # This test begins after a live reply already satisfied the owner at revision zero (no external send).
        registry._ctx._owner_reply_revision = 0
        written.append(_new_input(registry, tmp_path, 'owner'))
        if drained:
            live = registry._ctx
            _read_new_input(registry, SimpleNamespace(messages=live.messages, drive_root=tmp_path, task_id=live.task_id))
        return request(answer=draft, silent=True)

    def second():
        assert registry._ctx._delivery_candidate is None and not registry._ctx._completion_selected
        assert any(written[0] in str(row.get('content')) for row in calls[-1])
        assert any(f'kept unselected as answer_sha256={sha}' in str(row.get('content')) for row in calls[-1])
        return request(answer_sha256=sha, silent=True)

    def third():
        assert registry._ctx._delivery_candidate is None and not registry._ctx._completion_selected
        return request(answer=reply)

    text, usage, trace = run([first, second, third])
    assert text == reply and not usage.get('wake_silent') and len(calls) == 3
    assert trace['completion_refusals'][0]['reason'].startswith('owner_input_changed' if drained else 'owner_input_unread')
    assert trace['completion_refusals'][1]['reason'].startswith('owner_reply_owed')
    assert not any(draft in note for note in notes) and not trace.get('displaced_answer')


@pytest.mark.parametrize('silent', [False, True])
def test_saved_literal_finish_is_only_reselected_after_recovery_reads_new_mail(tmp_path, monkeypatch, silent):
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
        return finish(draft, silent=silent)

    def after_save():
        assert write_owner_message(tmp_path, words, 'author-task')

    def choose():
        live = ctxs[-1]
        content = json.dumps(live.messages, ensure_ascii=False)
        assert words in content and f'kept unselected as answer_sha256={sha}' in content
        assert live._completion_request is None and live._completion_selected is None
        assert live._delivery_candidate is None
        return finish(answer_sha256=sha, acceptance_subject={
            'owner_source_sha256': live._acceptance_observation['owner_source_sha256']})

    text, trace, asked, state = _after_worker_death(
        tmp_path, monkeypatch, [first], [choose], prepare=prepare, after_save=after_save)
    assert state['delivery']['_completion_request']['answer'] == draft
    assert bool(state['delivery']['_completion_request'].get('wake_silent')) is silent
    assert text == draft and asked == [1, 2]
    assert trace['delivery_candidate']['content_sha256'] == sha and 'displaced_answer' not in trace
