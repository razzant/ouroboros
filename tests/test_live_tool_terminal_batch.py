"""A control that ends a live call mid-batch leaves the batch's history honest, then propagates untouched.

Stop, Pause and accounting controls are terminal for the call. Effects that completed before them keep their exact
results in canonical history; the call they interrupted may have had its effect, and calls never entered say they did
not run. Sequential and parallel batches differ in what the remainder is. The ordinary loop keeps raising at once.
"""
import asyncio
import json
import threading
from concurrent.futures import Future, ThreadPoolExecutor

import pytest

from ouroboros.model_wait import ModelWaitInterrupted
from ouroboros.usage_accounting import (BillingAuthorityUnavailable, BudgetExceeded, ControlAuthorityUnavailable,
                                        UsageAccountingError)
from tests._extension_loader_shared import _clear_loader_state  # noqa: F401
from tests._live_world import host_world as host_world
from tests.test_live_tool_continuity import invocation, is_request, saved, unit_at


def tool_row(host, call_id):
    rows = [row for row in host.messages if row.get('role') == 'tool' and row.get('tool_call_id') == call_id]
    assert len(rows) == 1, (call_id, rows)
    return rows[0]


def effects(monkeypatch, behaviours):
    """Each named tool does what ``behaviours`` says and records that it was entered."""
    from ouroboros.tools.registry_core import ToolRegistry
    entered = []
    lock = threading.Lock()

    def execute_result(registry, name, arguments):
        with lock:
            entered.append(name)
        return behaviours[name](registry)
    monkeypatch.setattr(ToolRegistry, 'execute_result', execute_result)
    return entered


def completed(text='Exact completed effect result.', **meta):
    from ouroboros.tools.tool_result import ToolResult

    def behaviour(registry):
        return ToolResult(status='ok', code='OK', text=text, meta=meta)
    return behaviour


def raising(control):
    def behaviour(registry):
        raise control
    return behaviour


def batch_accounting(checkpoint):
    from ouroboros.outcomes import build_verification_ledger, derive_loop_outcome, refresh_verification_ledger_artifacts
    from ouroboros.post_task_synthesis import build_trace_summary, task_tool_metrics

    assert checkpoint['working']['boundary'] == 'post_batch'
    trace = checkpoint['trace']
    outcome = derive_loop_outcome('The call ended.', {}, trace)
    artifacts = {'status': 'not_applicable'}
    ledger = build_verification_ledger(task={}, loop_outcome=outcome, llm_trace=trace, artifact_bundle=artifacts)
    assert refresh_verification_ledger_artifacts(ledger, artifacts)['summary'] == ledger['summary']
    return (trace, outcome['outcome_axes']['execution'], ledger, task_tool_metrics(trace), build_trace_summary(trace))


def transcript_record(checkpoint, call_id):
    from ouroboros.tool_result_record import read_tool_result_record
    return read_tool_result_record(next(row for row in checkpoint['messages'] if row.get('tool_call_id') == call_id))


def logged(host, call_id):
    """The call's own primary rows in ``tools.jsonl``, by type."""
    rows = [json.loads(line) for line in (host.ctx.drive_root / 'logs' / 'tools.jsonl').read_text().splitlines()]
    return {row['type']: row for row in rows if row.get('tool_call_id') == call_id}


@pytest.mark.parametrize(('control', 'status', 'reason'), [
    (ModelWaitInterrupted('owner_stop'), 'interrupted', 'owner_stop'),
    (ModelWaitInterrupted('owner_pause'), 'interrupted', 'owner_pause'),
    (BudgetExceeded('Synthetic spend limit reached'), 'interrupted', 'spend_limit_global'),
    (UsageAccountingError('Synthetic accounting authority failure'), 'host_error', None),
    (ModelWaitInterrupted('owner_pause_authority_unreadable'), 'host_error', None),
], ids=['stop', 'pause', 'budget', 'accounting', 'unreadable-pause-authority'])
def test_a_control_after_a_completed_effect_keeps_it_and_names_the_rest(host_world, monkeypatch, control, status, reason):
    """Sequential: the first effect's exact result; the interrupted attempt with the outcome, invocation and reason of
    its own primary record; the third, never reached, answered in the transcript alone: no attempt, no trace row."""
    host = host_world.host
    host.ctx._accumulated_usage = {}  # where the delivered tool results are counted for pacing
    entered = effects(monkeypatch, {'write_file': completed(), 'edit_file': raising(control), 'run_shell': completed('Never.')})
    calls = [invocation('done', 'write_file', path='synthetic', content='done'),
             invocation('cut', 'edit_file', path='synthetic'), invocation('left', 'run_shell', cmd=['true'])]

    async def run():
        with pytest.raises(type(control)) as raised:
            await host.tool_batch(calls)
        assert raised.value is control, 'the original control object, never a substitute'
        checkpoint = saved(host)
        await host.finish()
        return checkpoint

    checkpoint = asyncio.run(run())
    assert entered == ['write_file', 'edit_file'], 'no effect reran and nothing started after the control'
    assert tool_row(host, 'done')['content'].startswith('Exact completed effect result.')
    assert not json.loads(json.dumps(tool_row(host, 'done').get('_tool_result_record', {}))).get('is_error')
    interrupted = tool_row(host, 'cut')['content']
    assert 'may' in interrupted and 'did not run' not in interrupted.lower() and 'not started' not in interrupted.lower()
    assert 'NOT STARTED' in tool_row(host, 'left')['content']
    unit = host.messages[unit_at(host.messages, 'done')]
    assert [call['id'] for call in unit['tool_calls']] == ['done', 'cut', 'left'], 'exact identities in their order'
    assert unit['tool_calls'] == calls
    ids = [row['tool_call_id'] for row in host.messages if row.get('role') == 'tool']
    assert ids == ['done', 'cut', 'left'], 'adjacent to their unit, in request order'
    assert sum(is_request(row, 'left') for row in host.messages) == 1
    assert not any('did not run: the call ended first' in str(row.get('content')) for row in host.messages), (
        'a call the batch already answered gets no second, contradicting fact')
    assert set(host.executed) == {'done', 'cut', 'left'}
    assert {'done', 'cut', 'left'} <= {row.get('tool_call_id') for row in checkpoint['messages']}, 'durable before the raise'
    trace, execution, ledger, metrics, summary = batch_accounting(checkpoint)
    rows = {row['tool_call_id']: row for row in trace['tool_calls']}
    assert [(key, row['status'], row['is_error'], row.get('control_reason')) for key, row in rows.items()] == [
        ('done', 'ok', False, None), ('cut', status, True, reason)], 'the member never reached is no trace row'
    primary, cut = logged(host, 'cut'), transcript_record(checkpoint, 'cut')
    assert (primary['tool_call']['status'], primary['tool_call'].get('control_reason')) == (status, reason)
    assert (cut['state'], cut['facts']['status'], cut['facts'].get('control_reason')) == ('recorded', status, reason)
    assert cut['invocation']['invocation_id'] == primary['tool_call_started']['invocation_id'] == (
        primary['tool_call']['invocation_id']), 'the issued attempt keeps its own identity'
    left = transcript_record(checkpoint, 'left')
    assert (left['state'], left['facts'].get('control_reason'), 'invocation' in left) == ('not_started', reason, False)
    assert not logged(host, 'left'), 'no attempt was issued for it'
    assert rows['done']['tool_result_code'] == 'OK' and 'tool_result_code' not in rows['cut']
    assert metrics['tool_call_counts'] == {'write_file': 1, 'edit_file': 1}
    activity = host.ctx._accumulated_usage['_pacing_tool_activity']
    assert {name: row['calls'] for name, row in activity.items()} == metrics['tool_call_counts']
    assert sum(row['error_calls'] for row in activity.values()) == metrics['tool_errors']
    assert metrics['tool_errors'] == int(status == 'host_error')
    assert [row['status'] for row in execution['unresolved_tool_errors']] == (['host_error'] if not reason else [])
    assert ledger['summary']['has_failures'] is (status == 'host_error')
    assert [(row['tool'], row['status'], row.get('control_reason')) for row in ledger['entries']
            if row['kind'] == 'tool_call'] == [('edit_file', status, reason)]
    assert 'run_shell' not in summary and (f'control_reason={reason}' in summary) == bool(reason)


def test_a_host_failure_mid_batch_leaves_the_same_whole_history_and_stays_itself(host_world, monkeypatch):
    from ouroboros import loop_tool_execution as execution
    host = host_world.host
    failure = RuntimeError('Synthetic host failure')
    original = execution._execute_with_timeout

    def execute(tools, call, *args):
        if call['id'] == 'cut':
            raise failure
        return original(tools, call, *args)
    monkeypatch.setattr(execution, '_execute_with_timeout', execute)
    entered = effects(monkeypatch, {'write_file': completed(), 'run_shell': completed('Never.')})

    async def run():
        with pytest.raises(RuntimeError) as raised:
            await host.tool_batch([invocation('done', 'write_file', path='s', content='d'), invocation('cut', 'edit_file', path='s'),
                                   invocation('left', 'run_shell', cmd=['true'])])
        assert raised.value is failure
        await host.finish()

    asyncio.run(run())
    assert entered == ['write_file']
    assert tool_row(host, 'done')['content'].startswith('Exact completed effect result.')
    assert 'may' in tool_row(host, 'cut')['content'] and 'NOT STARTED' in tool_row(host, 'left')['content']


@pytest.mark.parametrize('reason', ['owner_stop', 'owner_pause_authority_unreadable'])
def test_a_pre_handler_refusal_keeps_effect_phase_and_host_fault_separate(host_world, monkeypatch, reason):
    """An attempt its gate refused before the handler repeats its settlement, marked never entered: a control's is no
    error, the host's own failure is one; neither is an executed call, and the member after it is only answered."""
    from ouroboros import loop_tool_execution as execution
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted

    host = host_world.host
    host.ctx._accumulated_usage = {}
    refused = PhysicalDispatchInterrupted(reason)
    refused.invocation_not_started = True  # the ordinary pre-dispatch gate marks this phase on its exception
    monkeypatch.setattr(execution, '_execute_with_timeout', lambda *args: raising(refused)(None))

    async def run():
        with pytest.raises(PhysicalDispatchInterrupted) as raised:
            await host.tool_batch([invocation('refused', 'write_file', path='s', content='not written'),
                                   invocation('left', 'edit_file', path='s')])
        assert raised.value is refused
        checkpoint = saved(host)
        await host.finish()
        return checkpoint

    checkpoint = asyncio.run(run())
    trace, outcome, ledger, metrics, summary = batch_accounting(checkpoint)
    first, = trace['tool_calls']
    assert 'NOT STARTED' in first['result'] and (first['is_error'], first['invocation_not_started']) == (True, True)
    assert transcript_record(checkpoint, 'left')['state'] == 'not_started'
    assert metrics['tool_calls'] == 0 and metrics['tool_call_counts'] == {} and 'invocation_not_started=True' in summary
    activity = host.ctx._accumulated_usage['_pacing_tool_activity']
    assert list(activity) == ['write_file']
    assert (activity['write_file']['calls'], activity['write_file']['error_calls']) == (0, metrics['tool_errors'])
    if reason == 'owner_stop':
        assert (first['status'], first['control_reason']) == ('interrupted', reason)
        assert not ledger['summary']['has_failures'] and metrics['tool_errors'] == 0
        assert not outcome['unresolved_tool_errors']
    else:
        failing, = outcome['unresolved_tool_errors']
        assert first['status'] == 'host_error' and failing['invocation_not_started'] is True
        assert ledger['summary']['has_failures'] and metrics['tool_errors'] == 1


def test_a_control_keeps_an_effects_own_rows_and_metadata(host_world, monkeypatch):
    """What a completed effect produced beside its text still follows its unit."""
    host = host_world.host
    attached = {'role': 'user', 'content': 'An attachment the completed effect staged.', '_capture_source': 'synthetic'}

    def staging(registry):
        registry._ctx.messages.append(attached)
        return completed(marker='kept-metadata')(registry)
    effects(monkeypatch, {'write_file': staging, 'edit_file': raising(ModelWaitInterrupted('owner_pause'))})

    async def run():
        with pytest.raises(ModelWaitInterrupted):
            await host.tool_batch([invocation('done', 'write_file', path='s', content='d'), invocation('cut', 'edit_file', path='s')])
        await host.finish()

    asyncio.run(run())
    trace = next(row for row in host.trace['tool_calls'] if row['tool_call_id'] == 'done')
    assert trace['is_error'] is False and trace.get('tool_result_meta', {}).get('marker') == 'kept-metadata'
    last_tool = max(i for i, row in enumerate(host.messages) if row.get('role') == 'tool')
    assert any(row.get('content') == attached['content'] for row in host.messages[last_tool + 1:])


def test_a_typed_refusal_the_registry_returned_stays_its_answer_in_both_loops(host_world, monkeypatch):
    """A Pause refusal the registry returned before the handler is the host's answer, in a call's batch as in the
    ordinary loop: its status, error, code and meta stand as returned, it counts as it always did, and it is no
    executed check."""
    from ouroboros._outcome_receipts import executed_check
    from ouroboros.owner_pause import OwnerPauseRefused
    from ouroboros.tools.tool_result import launch_refusal_result
    host = host_world.host
    host.ctx._accumulated_usage = {}
    effects(monkeypatch, {'write_file': lambda registry: launch_refusal_result(OwnerPauseRefused('owner_pause'),
                                                                              not_started=True)})

    async def run():
        await host.tool_batch([invocation('refused', 'write_file', path='s', content='not written')])
        return saved(host)

    trace, _execution, _ledger, metrics, _summary = batch_accounting(asyncio.run(run()))
    live, = trace['tool_calls']
    pacing = host.ctx._accumulated_usage['_pacing_tool_activity']['write_file']
    assert (pacing['calls'], pacing['error_calls']) == (1, 1)
    assert ordinary_batch(host, [invocation('again', 'write_file', path='s', content='not written')]) == 1
    ordinary, = (row for row in host.trace['tool_calls'] if row['tool_call_id'] == 'again')
    keys = ('is_error', 'status', 'tool_result_code', 'tool_result_meta')
    assert {key: live[key] for key in keys} == {key: ordinary[key] for key in keys}
    assert (live['is_error'], live['status'], live['tool_result_code']) == (True, 'blocked', 'OWNER_PAUSE_NOT_STARTED')
    assert {key: live['tool_result_meta'].get(key) for key in ('owner_pause_not_started', 'control_reason')} == {
        'owner_pause_not_started': True, 'control_reason': 'owner_pause'}
    assert 'invocation_not_started' not in live, 'nothing rewrites the answer it returned'
    assert not executed_check({**live, 'tool': 'verify_and_record', 'args': {'contract_kind': 'explicit_command'}})
    assert (metrics['tool_calls'], metrics['tool_errors']) == (1, 1), 'counted as it always was'


def test_a_control_starts_no_call_tool_of_the_same_batch(host_world, monkeypatch):
    host = host_world.host
    control = ModelWaitInterrupted('owner_stop')
    effects(monkeypatch, {'write_file': raising(control)})
    ran = []

    async def handler(host, arguments):
        ran.append(arguments)
        return 'Never.'
    from ouroboros.contracts.live_conversation import CallTool
    host.call_tools['call_side'] = CallTool('call_side', 'Synthetic.', {'type': 'object', 'properties': {}}, handler)

    async def run():
        with pytest.raises(ModelWaitInterrupted) as raised:
            await host.tool_batch([invocation('cut', 'write_file', path='s', content='d'), invocation('side', 'call_side')])
        assert raised.value is control
        checkpoint = saved(host)
        await host.finish()
        return checkpoint

    checkpoint = asyncio.run(run())
    assert not ran and 'did not run' in tool_row(host, 'side')['content']
    assert [row['tool_call_id'] for row in host.messages if row.get('role') == 'tool'] == ['cut', 'side']
    trace, _execution, ledger, metrics, summary = batch_accounting(checkpoint)
    assert [(row['tool'], row['status']) for row in trace['tool_calls']] == [('write_file', 'interrupted')]
    side = transcript_record(checkpoint, 'side')
    assert (side['state'], side['facts']['control_reason']) == ('not_started', 'owner_stop')
    assert 'invocation' not in side, 'no attempt, so no invocation'
    assert not ledger['summary']['has_failures'] and (metrics['tool_calls'], metrics['tool_errors']) == (1, 0)
    assert 'call_side' not in summary


@pytest.mark.parametrize('refusal', ['ledger-write-failed', 'owner-stop'])
def test_a_call_tools_own_start_check_is_its_own_settlement(host_world, refusal):
    """The first call tool's own check failing in the host is that tool's one error, nothing run; a control the check
    reads ended the call before it, so it is only answered, as is every call tool after it."""
    from ouroboros.contracts.live_conversation import CallTool
    from ouroboros.contracts.realtime import RealtimeSetupError
    host, ran = host_world.host, []

    async def handler(host, arguments):
        ran.append(arguments)
        return 'Never.'
    for name in ('call_first', 'call_second'):
        host.call_tools[name] = CallTool(name, 'Synthetic.', {'type': 'object', 'properties': {}}, handler)
    admitted, check = [], host.check

    async def checked():  # the batch is admitted; the refusal reaches the first call tool's own check
        if admitted and refusal == 'ledger-write-failed':
            host._connection_ledger.failure = host._connection_ledger.failure or OSError('synthetic write failure')
        elif admitted:
            host._end_reason = ('owner_stop', 'ordinary owner control ended the call')
        admitted.append(True)
        await check()
    host.check = checked

    async def run():
        with pytest.raises(OSError if refusal == 'ledger-write-failed' else RealtimeSetupError) as raised:
            await host.tool_batch([invocation('first', 'call_first'), invocation('second', 'call_second')])
        assert raised.value is host._connection_ledger.failure or raised.value.code == 'owner_stop'
        checkpoint = saved(host)
        await host.finish()
        return checkpoint

    checkpoint = asyncio.run(run())
    assert not ran
    trace, execution, ledger, metrics, _summary = batch_accounting(checkpoint)
    second = transcript_record(checkpoint, 'second')
    assert (second['state'], 'invocation' in second) == ('not_started', False)
    if refusal == 'ledger-write-failed':
        assert 'its start check failed (OSError)' in tool_row(host, 'first')['content']
        assert 'an earlier call in this batch failed' in tool_row(host, 'second')['content']
        first, = trace['tool_calls']
        keys = ('tool', 'tool_call_id', 'status', 'is_error', 'invocation_not_started')
        assert [first.get(key) for key in keys] == ['call_first', 'first', 'host_error', True, True]
        assert ledger['summary']['has_failures'] and (metrics['tool_calls'], metrics['tool_errors']) == (0, 1)
        assert [row['status'] for row in execution['unresolved_tool_errors']] == ['host_error']
    else:
        assert not trace['tool_calls']
        assert transcript_record(checkpoint, 'first')['facts']['control_reason'] == 'owner_stop'
        for call_id in ('first', 'second'):
            assert 'the call ended first' in tool_row(host, call_id)['content']
        assert not ledger['summary']['has_failures'] and metrics['tool_errors'] == 0


@pytest.mark.parametrize(('failure', 'typed'), [(RuntimeError('Synthetic handler failure'), None),
                                                (ModelWaitInterrupted('owner_pause'), ('interrupted', 'owner_pause'))],
                         ids=['ordinary-failure', 'control'])
def test_a_call_tool_that_raised_is_typed_only_when_a_control_interrupted_it(host_world, failure, typed):
    """A call tool's own failure after entry keeps the plain row and accounting it always had; a control interrupting
    its handler is the interruption, named. The call tool after it is only answered."""
    from ouroboros.contracts.live_conversation import CallTool
    host = host_world.host

    async def handler(host, arguments):
        raise failure
    host.call_tools['call_side'] = CallTool('call_side', 'Synthetic.', {'type': 'object', 'properties': {}}, handler)

    async def run():
        with pytest.raises(type(failure)) as raised:
            await host.tool_batch([invocation('side', 'call_side'), invocation('after', 'call_side')])
        assert raised.value is failure
        checkpoint = saved(host)
        await host.finish()
        return checkpoint

    checkpoint = asyncio.run(run())
    trace, execution, ledger, metrics, _summary = batch_accounting(checkpoint)
    side, = trace['tool_calls']
    if typed is None:
        assert side['result'] == f'Call tool failed: {type(failure).__name__}'
        assert set(side) == {'name', 'call_id', 'result'}, 'the plain row'
    else:
        assert (side['tool'], side['tool_call_id'], side['status'], side['control_reason'], side['is_error']) == (
            'call_side', 'side', *typed, True)
        assert typed[1] in side['result'] and 'effect is unknown' in side['result']
    assert transcript_record(checkpoint, 'after')['state'] == 'not_started'
    assert not execution['unresolved_tool_errors'] and not ledger['summary']['has_failures']
    assert metrics['tool_errors'] == 0


def test_call_tool_reason_reaches_history_and_model_under_its_own_id():
    from types import SimpleNamespace
    from ouroboros.contracts.realtime import RealtimeControl
    from ouroboros.live_tool_lane import _call_tools
    from ouroboros.realtime_setup import rows_for_engine
    from ouroboros.tool_result_record import read_tool_result_record

    boundary = RealtimeControl('sample_boundary', 'End of sample.')
    answers = iter([ValueError('sample value'), TypeError('sample type'), 'sample_boundary', boundary])

    async def read_label(host, arguments):
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    async def ready():
        pass

    host = SimpleNamespace(check=ready, ctx=SimpleNamespace(), _end_reason=None,
        hub=SimpleNamespace(closed=False, ended_by_owner=False),
        call_tools={'label': SimpleNamespace(name='label', handler=read_label)})
    calls = [invocation(key, 'label') for key in ('value', 'type', 'text', 'current', 'later')]
    replies, trace, ended = asyncio.run(_call_tools(host, calls, None))
    assert ended is boundary
    assert [row['content'] for row in replies[:3]] == [
        'Call tool argument error: sample value', 'Call tool argument error: sample type', 'sample_boundary']
    current, later = map(read_tool_result_record, replies[3:])
    assert [row['call_id'] for row in trace] == ['value', 'type', 'text', 'current']
    assert current['state'] == 'recorded' and current['invocation']['tool_call_id'] == 'current'
    assert current['invocation']['invocation_id'] == trace[-1]['invocation_id']
    assert (later['state'], later['tool_call_id'], 'invocation' in later) == ('not_started', 'later', False)
    assert current['facts']['control_reason'] == later['facts']['control_reason'] == 'sample_boundary'
    wire = rows_for_engine(replies, vision=True)
    assert wire[-2]['content'] == replies[-2]['content'] == trace[-1]['result']
    assert 'sample_boundary' in wire[-2]['content'] and 'effect is unknown' in wire[-2]['content']
    assert 'did not run' in wire[-1]['content'] and 'sample_boundary' in wire[-1]['content']


def test_answered_call_tools_keep_their_plain_rows(host_world, monkeypatch):
    """A call tool that answered, with an argument error too, keeps the plain row and accounting it always had."""
    host = host_world.host
    effects(monkeypatch, {'write_file': completed()})
    malformed = {'id': 'bad', 'type': 'function', 'function': {'name': 'set_test_language', 'arguments': '[]'}}

    async def run():
        await host.tool_batch([invocation('done', 'write_file', path='s', content='d'),
                               invocation('side', 'set_test_language', languages=['en']), malformed])
        checkpoint = saved(host)
        await host.finish()
        return checkpoint

    trace, execution, ledger, metrics, _summary = batch_accounting(asyncio.run(run()))
    assert host.state['languages'] == ['en'] and 'argument error' in tool_row(host, 'bad')['content']
    done, side, bad = trace['tool_calls']
    assert (done['tool_call_id'], done['status'], done['is_error']) == ('done', 'ok', False)
    assert [set(row) for row in (side, bad)] == [{'name', 'call_id', 'result'}] * 2
    assert not execution['unresolved_tool_errors'] and metrics['tool_errors'] == 0
    assert not [row for row in ledger['entries'] if row['kind'] == 'tool_call']


def test_a_publication_failure_never_replaces_the_control(host_world, monkeypatch):
    host = host_world.host
    control = ModelWaitInterrupted('owner_stop')
    effects(monkeypatch, {'write_file': raising(control)})

    def broken(*args, **kwargs):
        raise OSError('Synthetic checkpoint failure')
    monkeypatch.setattr(host, 'checkpoint', lambda boundary: broken() if boundary == 'post_batch' else None)

    async def run():
        with pytest.raises(ModelWaitInterrupted) as raised:
            await host.tool_batch([invocation('cut', 'write_file', path='s', content='d')])
        assert raised.value is control
    asyncio.run(run())


def test_without_a_control_a_publication_failure_stays_itself(host_world, monkeypatch):
    host = host_world.host
    effects(monkeypatch, {'write_file': completed()})

    def broken(*args, **kwargs):
        raise OSError('Synthetic checkpoint failure')
    monkeypatch.setattr(host, 'checkpoint', lambda boundary: broken() if boundary == 'post_batch' else None)

    async def run():
        with pytest.raises(OSError, match='Synthetic checkpoint failure'):
            await host.tool_batch([invocation('done', 'write_file', path='s', content='d')])
    asyncio.run(run())


# --- parallel batches: what a sibling did is known only after the pool has settled ----------------------


class DeterministicPool:
    """Runs the batch's first ``started`` submissions at once; the rest stay queued until a shutdown cancels them.
    A call's own one-worker pool stays real."""

    def __init__(self, started):
        self.started, self.queued, self.shutdowns = started, [], []

    def __call__(self, max_workers):
        return self if max_workers > 1 else ThreadPoolExecutor(max_workers=max_workers)

    def submit(self, function, *args):
        future = Future()
        if self.started:
            self.started -= 1
            try:
                future.set_result(function(*args))
            except BaseException as exc:  # a real worker hands any failure to its future
                future.set_exception(exc)
        else:
            self.queued.append(future)
        return future

    def shutdown(self, wait, cancel_futures):
        self.shutdowns.append((wait, cancel_futures))
        if cancel_futures:
            for future in self.queued:
                future.cancel()


def parallel(monkeypatch):
    """The whole batch runs as the legacy pool, under its own rule for an escaped exception."""
    from ouroboros import loop_tool_execution as execution
    monkeypatch.setattr(execution, 'legacy_pool_response', lambda names: True)
    return execution


def test_a_parallel_batch_keeps_finished_siblings_and_says_what_never_began(host_world, monkeypatch):
    host = host_world.host
    execution = parallel(monkeypatch)
    control, other = ModelWaitInterrupted('owner_stop'), BudgetExceeded('Synthetic spend limit reached')
    pool = DeterministicPool(4)
    monkeypatch.setattr(execution, 'ThreadPoolExecutor', pool)

    original = execution._execute_with_timeout

    def execute(tools, call, *args):
        if call['id'] == 'broken':  # outside the tool's own error conversion: the batch's generic path
            raise RuntimeError('Synthetic worker failure')
        return original(tools, call, *args)
    monkeypatch.setattr(execution, '_execute_with_timeout', execute)
    entered = effects(monkeypatch, {'read_file': completed('First sibling.'), 'list_available_tools': raising(control),
                                    'get_task_result': raising(other), 'search_code': completed('Never.')})
    calls = [invocation('done', 'read_file', path='s'), invocation('cut', 'list_available_tools'),
             invocation('cut-too', 'get_task_result', task_id='s'), invocation('broken', 'search_code', query='s'),
             invocation('left', 'search_code', query='t')]

    async def run():
        with pytest.raises((ModelWaitInterrupted, BudgetExceeded)) as raised:
            await host.tool_batch(calls)
        assert raised.value in (control, other), 'one original control, whichever the batch saw first'
        await host.finish()

    asyncio.run(run())
    assert sorted(entered) == ['get_task_result', 'list_available_tools', 'read_file']
    assert pool.shutdowns == [(True, True)], 'started siblings are joined and queued ones cancelled, as before'
    assert tool_row(host, 'done')['content'].startswith('First sibling.')
    for key in ('cut', 'cut-too'):
        assert 'may' in tool_row(host, key)['content'] and 'NOT STARTED' not in tool_row(host, key)['content']
    assert 'Synthetic worker failure' in tool_row(host, 'broken')['content']
    assert 'NOT STARTED' in tool_row(host, 'left')['content']
    assert [row['tool_call_id'] for row in host.messages if row.get('role') == 'tool'] == [call['id'] for call in calls]


def test_a_real_pool_lets_running_siblings_finish_and_records_them(host_world, monkeypatch):
    """A real worker that was already inside its effect finishes it; its exact result is what history shows."""
    host = host_world.host
    parallel(monkeypatch)
    raised_control = threading.Event()
    control = ModelWaitInterrupted('owner_stop')

    def interrupt(registry):
        raised_control.set()
        raise control

    def sibling(registry):
        assert raised_control.wait(10)
        return completed('Sibling finished after the control.')(registry)
    effects(monkeypatch, {'read_file': sibling, 'list_available_tools': interrupt})

    async def run():
        with pytest.raises(ModelWaitInterrupted) as raised:
            await host.tool_batch([invocation('done', 'read_file', path='s'), invocation('cut', 'list_available_tools')])
        assert raised.value is control
        await host.finish()

    asyncio.run(run())
    assert tool_row(host, 'done')['content'].startswith('Sibling finished after the control.')
    assert 'may' in tool_row(host, 'cut')['content']


# --- the ordinary loop keeps its semantics ------------------------------------------------------------


def ordinary_batch(host, calls, messages=None):
    from ouroboros.loop_tool_execution import handle_tool_calls
    return handle_tool_calls(calls, host.tools.copy_for(host.ctx), host.ctx.drive_root / 'logs', host.ctx.task_id,
                             host.executor, [] if messages is None else messages, host.trace, lambda _: None)


def test_the_ordinary_sequential_loop_still_raises_at_once_and_starts_nothing_after(host_world, monkeypatch):
    host = host_world.host
    control = ModelWaitInterrupted('owner_stop')
    entered = effects(monkeypatch, {'write_file': completed(), 'edit_file': raising(control), 'run_shell': completed('Never.')})
    with pytest.raises(ModelWaitInterrupted) as raised:
        ordinary_batch(host, [invocation('done', 'write_file', path='s', content='d'), invocation('cut', 'edit_file', path='s'),
                              invocation('left', 'run_shell', cmd=['true'])])
    assert raised.value is control and entered == ['write_file', 'edit_file']


def test_the_ordinary_parallel_loop_still_raises_after_joining_its_siblings(host_world, monkeypatch):
    host = host_world.host
    execution = parallel(monkeypatch)
    pool = DeterministicPool(2)
    monkeypatch.setattr(execution, 'ThreadPoolExecutor', pool)
    control = ModelWaitInterrupted('owner_stop')
    effects(monkeypatch, {'read_file': completed('Sibling.'), 'list_available_tools': raising(control), 'search_code': completed('Never.')})
    with pytest.raises(ModelWaitInterrupted) as raised:
        ordinary_batch(host, [invocation('done', 'read_file', path='s'), invocation('cut', 'list_available_tools'),
                              invocation('left', 'search_code', query='s')])
    assert raised.value is control and pool.shutdowns == [(True, True)]


def test_a_parallel_batch_without_control_returns_results_in_request_order(host_world, monkeypatch):
    host = host_world.host
    execution = parallel(monkeypatch)

    def broken(tools, call, *args):
        if call['id'] == 'broken':
            raise RuntimeError('Synthetic worker failure')
        return original(tools, call, *args)
    original = execution._execute_with_timeout
    monkeypatch.setattr(execution, '_execute_with_timeout', broken)
    effects(monkeypatch, {'read_file': completed('First.'), 'search_code': completed('Second.')})
    results, control = batch_of(host, [invocation('first', 'read_file', path='s'), invocation('broken', 'search_code', query='s'),
                                       invocation('second', 'search_code', query='t')])
    assert control is None
    assert [row['tool_call_id'] for row in results] == ['first', 'broken', 'second']
    assert results[0]['result'] == 'First.' and results[2]['result'] == 'Second.'
    assert results[1]['is_error'] and results[1]['tool_result'].code == 'EXECUTOR_ERROR'
    assert 'TOOL_ERROR' in results[1]['result'] and 'Synthetic worker failure' in results[1]['result']


# --- groups: consecutive calls of the together class run at once, everything else alone, in order -------------------


def batch_of(host, calls):
    from ouroboros.loop_tool_execution import execute_tool_batch
    return execute_tool_batch(calls, host.tools.copy_for(host.ctx), host.ctx.drive_root / 'logs', host.ctx.task_id,
                              host.executor, host.trace)


def test_a_group_runs_at_once_and_a_single_call_starts_only_after_everything_before_it(host_world, monkeypatch):
    host = host_world.host
    barrier, lock, log = threading.Barrier(2, timeout=10), threading.Lock(), []

    def alone(text):
        def behaviour(registry):
            with lock:
                log.append(('start', text))
            with lock:
                log.append(('end', text))
            return completed(text)(registry)
        return behaviour

    def together(text):
        def behaviour(registry):
            with lock:
                log.append(('start', text))
            barrier.wait()  # only a partner running at the same time releases it
            with lock:
                log.append(('end', text))
            return completed(text)(registry)
        return behaviour
    effects(monkeypatch, {'edit_text': alone('Edited.'), 'read_file': together('Read.'),
                          'knowledge_read': together('Note.'), 'write_file': alone('Written.')})
    calls = [invocation('edit', 'edit_text', path='s'), invocation('read', 'read_file', path='s'),
             invocation('note', 'knowledge_read', topic='t'), invocation('write', 'write_file', path='s', content='c')]
    results, control = batch_of(host, calls)
    assert control is None
    assert [row['tool_call_id'] for row in results] == ['edit', 'read', 'note', 'write'], 'request order'
    assert [row['result'] for row in results] == ['Edited.', 'Read.', 'Note.', 'Written.']
    assert log[:2] == [('start', 'Edited.'), ('end', 'Edited.')], 'the group starts after the edit returned'
    assert {entry[0] for entry in log[2:4]} == {'start'} and {entry[0] for entry in log[4:6]} == {'end'}, (
        'both members were inside their handlers at once')
    assert log[6:] == [('start', 'Written.'), ('end', 'Written.')], 'the write starts after the group ended'


@pytest.mark.parametrize('control', [ModelWaitInterrupted('owner_stop'), BudgetExceeded('Synthetic spend limit reached'),
                                     ModelWaitInterrupted('finalize_requested')], ids=['stop', 'budget', 'wrap-up'])
def test_a_control_in_a_group_lets_started_members_finish_and_starts_nothing_after(host_world, monkeypatch, control):
    host = host_world.host
    raised_control = threading.Event()

    def interrupt(registry):
        raised_control.set()
        raise control

    def sibling(registry):
        assert raised_control.wait(10)
        return completed('Member finished after the control.')(registry)
    entered = effects(monkeypatch, {'read_file': sibling, 'knowledge_read': interrupt, 'write_file': completed('Never.')})
    calls = [invocation('done', 'read_file', path='s'), invocation('cut', 'knowledge_read', topic='t'),
             invocation('left', 'write_file', path='s', content='c')]
    results, raised = batch_of(host, calls)
    assert raised is control and sorted(entered) == ['knowledge_read', 'read_file'], 'the next segment never began'
    rows = {row['tool_call_id']: row['result'] for row in results}
    assert rows['done'] == 'Member finished after the control.', 'a started member keeps its exact result'
    assert 'may' in rows['cut'] and 'NOT STARTED' not in rows['cut']
    assert 'NOT STARTED' in rows['left']
    messages = []
    with pytest.raises(type(control)):
        ordinary_batch(host, calls, messages)
    # A spent limit pauses the work: after Resume it reads what was finished, and pays for it once. A Wrap up asks for one
    # last answer, which reads it too; a provider refuses a request with an unanswered call. A Stop ends the work.
    kept = {row['tool_call_id']: row['content'] for row in messages}
    assert kept == ({} if getattr(control, 'control_reason', '') == 'owner_stop' else rows)


@pytest.mark.parametrize('control', [BudgetExceeded('Synthetic spend limit reached'), ModelWaitInterrupted('owner_pause'), None],
                         ids=['budget', 'pause', 'nothing'])
def test_what_ended_an_ordinary_batch_ends_it_even_when_its_results_cannot_be_recorded(host_world, monkeypatch, control):
    """A busy store at that moment must not turn a pause into a lost work: the pause goes on over calls closed as unknown.
    Where nothing ended the batch, the failure stays itself."""
    from ouroboros import loop_tool_execution

    host = host_world.host
    effects(monkeypatch, {'read_file': completed('Read.'), 'write_file': raising(control) if control else completed('Written.')})

    def broken(*_args, **_kwargs):
        raise OSError('Synthetic busy store')
    monkeypatch.setattr(loop_tool_execution, 'process_tool_results', broken)
    calls = [invocation('done', 'read_file', path='s'), invocation('cut', 'write_file', path='s', content='c')]
    messages = [{'role': 'assistant', 'content': '', 'tool_calls': calls}]
    with pytest.raises(type(control) if control else OSError) as raised:
        ordinary_batch(host, calls, messages)
    assert control is None or raised.value is control
    assert [(row['tool_call_id'], 'UNKNOWN' in row['content']) for row in messages[1:]] == (
        [('done', True), ('cut', True)] if control else [])


@pytest.mark.parametrize('error,kept', [
    (BudgetExceeded('Synthetic spend limit reached'), True), (BillingAuthorityUnavailable('Synthetic busy ledger'), True),
    (ControlAuthorityUnavailable('Synthetic unread fence'), True),
    (ModelWaitInterrupted('owner_launch_authority_unavailable'), True),
    (BillingAuthorityUnavailable('Synthetic foreign lineage', kind='refused'), False)],
    ids=['money', 'unread-ledger', 'unread-fence', 'unread-launch-lock', 'refused-for-good'])
def test_a_pause_of_the_host_saves_the_finished_batch_before_it_waits(monkeypatch, error, kept):
    """Such a pause waits for whatever still runs before it writes its own source. The worker can die in that wait, and
    what it saved last must already hold the results that were paid for. An authority refused for good parks nothing:
    its batch leaves before its results are closed."""
    from types import SimpleNamespace

    from ouroboros import loop
    saved = []
    limit = SimpleNamespace(messages=[], tool_schemas=[], drive_logs=None, task_id='t', llm_trace={}, emit_progress=None,
                            accumulated_usage={}, round_idx=1)

    def batch(*_args, **_kwargs):
        limit.messages.append({'role': 'tool', 'tool_call_id': 'done', 'content': 'Paid answer.'})
        raise error

    def parks(_limit, control, **_kwargs):
        raise control
    monkeypatch.setattr(loop, 'handle_tool_calls', batch)
    monkeypatch.setattr(loop, '_handle_model_wait_control', parks)
    monkeypatch.setattr(loop.working_checkpoint, 'save_or_log', lambda ctx, boundary: saved.append((boundary, len(ctx.messages))))
    with pytest.raises(type(error)) as raised:
        loop._dispatch_tool_batch(limit, SimpleNamespace(_ctx=SimpleNamespace()), [], None, None)
    assert raised.value is error and saved == [('post_batch', 1)] * kept


@pytest.mark.parametrize('shape', ['mixed', 'older-reads', 'old-new', 'new-new'])
def test_an_exception_escaping_a_group_member_keeps_the_rule_the_response_had(host_world, monkeypatch, shape):
    """A response of only the older reads keeps the pool's row; any other response, a group of newer names included,
    ends where the exception escaped, its started members still settle and the segment after it never begins."""
    from ouroboros import loop_tool_execution as execution
    host = host_world.host
    failure = RuntimeError('Synthetic staging failure')
    original = execution._execute_with_timeout

    def execute(tools, call, *args):
        if call['id'] == 'broken':
            raise failure
        return original(tools, call, *args)
    monkeypatch.setattr(execution, '_execute_with_timeout', execute)
    first, member, last = {'mixed': ('read_file', 'knowledge_read', 'write_file'),
                           'older-reads': ('read_file', 'search_code', 'search_code'),
                           'old-new': ('read_file', 'knowledge_read', None), 'new-new': ('tree_read', 'knowledge_read', None)}[shape]
    entered = effects(monkeypatch, {first: completed('Read.'), member: completed('Unused.'), last: completed('Last.')})
    calls = [invocation('read', first, path='s'), invocation('broken', member, query='s'),
             *([invocation('last', last, path='s')] if last else [])]
    results, raised = batch_of(host, calls)
    rows = {row['tool_call_id']: row for row in results}
    assert rows['read']['result'] == 'Read.'
    if shape == 'older-reads':
        assert execution.call_segments([call['function']['name'] for call in calls]) == [[0, 1, 2]]
        assert raised is None and rows['last']['result'] == 'Last.'
        assert rows['broken']['tool_result'].code == 'EXECUTOR_ERROR' and 'Synthetic staging failure' in rows['broken']['result']
        return
    assert raised is failure and 'may' in rows['broken']['result'], 'the escaped exception ends the response, as before'
    if shape != 'mixed':
        assert execution.call_segments([call['function']['name'] for call in calls]) == [[0, 1]]
        return
    assert execution.call_segments([call['function']['name'] for call in calls]) == [[0, 1], [2]]
    assert 'write_file' not in entered and 'NOT STARTED' in rows['last']['result'], 'the next segment never began'


def test_of_several_endings_in_one_group_the_first_by_request_index_ends_the_response(host_world, monkeypatch):
    """The earlier call's budget refusal is what the loop above reads, as one call at a time gave it, even when a later
    member's staging failure settled first; the started members settle and the write never begins."""
    from ouroboros import loop_tool_execution as execution
    host = host_world.host
    budget, failure, failed = BudgetExceeded('Synthetic spend limit reached'), RuntimeError('Synthetic staging'), threading.Event()
    original = execution._execute_with_timeout

    def execute(tools, call, *args):
        if call['id'] == 'later':
            failed.set()
            raise failure
        return original(tools, call, *args)
    monkeypatch.setattr(execution, '_execute_with_timeout', execute)

    def refused(registry):
        assert failed.wait(10)
        raise budget
    entered = effects(monkeypatch, {'read_file': refused, 'knowledge_read': completed(), 'write_file': completed('Never.')})
    calls = [invocation('first', 'read_file', path='s'), invocation('later', 'knowledge_read', topic='t'),
             invocation('write', 'write_file', path='s', content='c')]
    results, raised = batch_of(host, calls)
    assert raised is budget, 'first by request index, not by completion'
    rows = {row['tool_call_id']: row['result'] for row in results}
    assert 'may' in rows['first'] and 'may' in rows['later'] and 'NOT STARTED' in rows['write']
    assert 'write_file' not in entered


def test_a_group_whose_thread_cannot_start_runs_the_rest_alone_and_keeps_every_result(host_world, monkeypatch):
    """The second submit fails as on a PID-limited container, after the pool queued its item: every member runs once,
    the queued item by whichever takes it first, the rest alone in order; no result is lost."""
    from ouroboros import loop_tool_execution as execution
    host = host_world.host
    submits = []

    class NoSecondThread(ThreadPoolExecutor):
        def submit(self, *args, **kwargs):
            future = super().submit(*args, **kwargs)
            if self._max_workers > 1:
                submits.append(future)
                if len(submits) == 2:
                    raise RuntimeError("can't start new thread")
            return future
    monkeypatch.setattr(execution, 'ThreadPoolExecutor', NoSecondThread)
    entered = effects(monkeypatch, {'read_file': completed('Read.'), 'knowledge_read': completed('Note.'),
                                    'tree_read': completed('Tree.'), 'write_file': completed('Written.')})
    calls = [invocation('read', 'read_file', path='s'), invocation('note', 'knowledge_read', topic='t'),
             invocation('tree', 'tree_read'), invocation('write', 'write_file', path='s', content='c')]
    results, raised = batch_of(host, calls)
    assert raised is None and len(submits) == 2
    assert [row['result'] for row in results] == ['Read.', 'Note.', 'Tree.', 'Written.']
    assert sorted(entered) == ['knowledge_read', 'read_file', 'tree_read', 'write_file'], 'each call entered once'


@pytest.mark.parametrize('windows', ['both', 'later-only'])
def test_a_delivery_confirmed_while_a_group_runs_rides_one_row(host_world, monkeypatch, windows):
    """A connector confirms an earlier send of this conversation while two reads run. Each call measures its own
    window, as one call at a time does; a confirmation inside both windows rides only the first of their rows by
    request index, and one inside only the later member's window stays on that member."""
    from ouroboros import loop_tool_execution as execution, presence_context
    host = host_world.host
    confirmed, read_entered, read_closed, lock = threading.Event(), threading.Event(), threading.Event(), threading.Lock()
    reads_on, outer = {}, {}  # receipt reads per thread; the thread each call's window is measured on

    def receipts(ctx):
        with lock:
            me = threading.get_ident()
            reads_on[me] = reads_on.get(me, 0) + 1
            seen = confirmed.is_set()  # before the wake-up below: a confirmation it lets happen is outside this read
            if outer.get('read') == me and reads_on[me] == 2:
                read_closed.set()  # the read's own window has closed
        return frozenset({('earlier-send', '0')}) if seen else frozenset()
    monkeypatch.setattr(presence_context, 'confirmed_delivery_receipts', receipts)
    original = execution._execute_with_timeout

    def measured(tools, call, *args):
        outer[call['id']] = threading.get_ident()
        return original(tools, call, *args)
    monkeypatch.setattr(execution, '_execute_with_timeout', measured)

    def reading(registry):
        read_entered.set()
        if windows == 'both':
            assert confirmed.wait(10)
        return completed('Read.')(registry)

    def confirming(registry):
        assert (read_entered if windows == 'both' else read_closed).wait(10)
        confirmed.set()
        return completed('Mapped.')(registry)
    effects(monkeypatch, {'read_file': reading, 'memory_map': confirming})
    results, raised = batch_of(host, [invocation('read', 'read_file', path='s'), invocation('map', 'memory_map')])
    assert raised is None
    carried = [row['tool_call_id'] for row in results if row.get('result_meta', {}).get('presence_delivery_confirmed')]
    assert carried == (['read'] if windows == 'both' else ['map']), carried
    assert results[carried[0] == 'map']['result_meta']['presence_delivery_confirmed'] == [('earlier-send', '0')]


# --- what the target did must stay so: the receipt window per call, the legacy pool's surfaced control ---------------


@pytest.mark.parametrize('when', ['before', 'after-success', 'after-stop'])
def test_a_presence_store_failure_keeps_the_rows_and_the_original_control(host_world, monkeypatch, when):
    """The receipt reads sit inside each call's own error protocol: a store failure before the call or after its
    effect ends the response as that call's control, with every row, and never escapes the batch; a Stop the call
    already raised is never replaced, because no read follows it."""
    from ouroboros import presence_context
    from ouroboros.store import StoreLost
    host = host_world.host
    lost, stop, broken = StoreLost('Synthetic unreadable dialogue store'), ModelWaitInterrupted('owner_stop'), []

    def receipts(ctx):
        if broken:
            raise lost
        return frozenset()
    monkeypatch.setattr(presence_context, 'confirmed_delivery_receipts', receipts)

    def write(registry):
        broken.append(True)  # every read from now on fails
        if when == 'after-stop':
            raise stop
        return completed('Written.')(registry)
    if when == 'before':
        broken.append(True)
    entered = effects(monkeypatch, {'write_file': write, 'edit_text': completed('Never.')})
    calls = [invocation('write', 'write_file', path='s', content='c'), invocation('edit', 'edit_text', path='s')]
    results, raised = batch_of(host, calls)
    assert raised is (stop if when == 'after-stop' else lost), repr(raised)
    assert entered == ([] if when == 'before' else ['write_file']), 'nothing started after the control'
    assert [row['tool_call_id'] for row in results] == ['write', 'edit']
    assert 'may' in results[0]['result'] and 'NOT STARTED' in results[1]['result']


def test_the_legacy_pool_reports_the_control_its_collector_surfaced(host_world, monkeypatch):
    """A worker records its budget refusal first but is preempted before its future settles, while a sibling's Stop
    settles and ends the collection: the response ends with the Stop, as the old pool did; both rows stay their own."""
    from ouroboros import loop_tool_execution as execution
    host = host_world.host
    budget, stop = BudgetExceeded('Synthetic spend limit reached'), ModelWaitInterrupted('owner_stop')
    recorded, leaving = threading.Event(), threading.Event()
    publish = Future.set_exception

    def late_publish(future, error):
        if error is budget:
            recorded.set()
            assert leaving.wait(10)
        return publish(future, error)

    class Pool(ThreadPoolExecutor):
        def shutdown(self, *args, **kwargs):
            leaving.set()
            return super().shutdown(*args, **kwargs)

    def execute(tools, call, *args):
        if call['id'] == 'search':
            raise budget
        assert recorded.wait(10)
        raise stop
    monkeypatch.setattr(Future, 'set_exception', late_publish)
    monkeypatch.setattr(execution, 'ThreadPoolExecutor', Pool)
    monkeypatch.setattr(execution, '_execute_with_timeout', execute)
    calls = [invocation('search', 'web_search', query='q'), invocation('read', 'read_file', path='s')]
    assert execution.legacy_pool_response([call['function']['name'] for call in calls])
    results, raised = batch_of(host, calls)
    assert raised is stop, repr(raised)
    assert 'spend_limit_global' in results[0]['result'] and 'owner_stop' in results[1]['result']


def test_a_legacy_sibling_ending_outside_exception_after_a_control_keeps_its_own_error(host_world, monkeypatch):
    """After a Stop ended collection, an entered sibling that raised SystemExit gets its Unexpected error row, as on
    the old pool, never NOT STARTED."""
    from ouroboros import loop_tool_execution as execution
    host = host_world.host
    stop, ready, leaving = ModelWaitInterrupted('owner_stop'), threading.Event(), threading.Event()

    class Pool(ThreadPoolExecutor):
        def shutdown(self, *args, **kwargs):
            leaving.set()
            return super().shutdown(*args, **kwargs)

    def execute(tools, call, *args):
        if call['id'] == 'read':
            ready.set()
            assert leaving.wait(10)
            raise SystemExit('Synthetic worker exit')
        assert ready.wait(10)
        raise stop
    monkeypatch.setattr(execution, 'ThreadPoolExecutor', Pool)
    monkeypatch.setattr(execution, '_execute_with_timeout', execute)
    results, raised = batch_of(host, [invocation('read', 'read_file', path='s'), invocation('search', 'web_search', query='q')])
    assert raised is stop
    assert 'Unexpected error: Synthetic worker exit' in results[0]['result'], results[0]['result']
    assert 'owner_stop' in results[1]['result'] and 'NOT STARTED' not in results[1]['result']


@pytest.mark.parametrize('raw', [{'id': 'raw', 'function': None}, {'id': 'raw', 'function': 'read_file'}, 'read_file'],
                         ids=['none', 'string-function', 'string-call'])
def test_a_malformed_call_ends_the_response_where_the_target_did(host_world, monkeypatch, raw):
    """The mode is chosen by the old pool's own lazy, strict question. After a writing call it stops at that call's
    name, so the write lands and the malformed call fails when reached; after only legacy names it reaches the
    malformed call and raises before anything, so no paid call of the prefix starts."""
    host = host_world.host
    entered = effects(monkeypatch, {'write_file': completed('Written.'), 'web_search': completed('Paid.'),
                                    'schedule_subagent': completed('Spawned.')})
    with pytest.raises(AttributeError, match="has no attribute 'get'"):
        batch_of(host, [invocation('write', 'write_file', path='s', content='c'), raw])
    assert entered == ['write_file'], 'the write before the malformed call runs'
    with pytest.raises(AttributeError, match="has no attribute 'get'"):
        batch_of(host, [invocation('search', 'web_search', query='q'), invocation('spawn', 'schedule_subagent'), raw])
    assert entered == ['write_file'], 'nothing of a legacy-only prefix is entered'
