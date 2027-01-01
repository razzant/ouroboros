"""Local invocation lifetime and independent physical custody through consumers."""
import multiprocessing
import os
import queue as stdqueue
import subprocess
import sys
import threading
import time

import pytest

from tests.test_batch4_producer_custody import _registry, _docker
from tests.test_worker_crash_retry import _isolate_worker_crash_state  # noqa: F401 - autouse reaper isolation



def _assert_consumers(root, registry, queue, workers, held):
    from ouroboros.model_sleep import cold_blockers
    from ouroboros.owner_pause import read_fence
    from supervisor.owner_pause_control import request_owner_pause, refresh_owner_pause_tree
    from supervisor.continuation_admission import admit_continuation, conflicting_writers
    from tests.test_owner_continue import NONCE, _interrupted

    assert bool(cold_blockers(registry._ctx)) is held
    assert request_owner_pause('root', request_id='custody-proof')['ok']
    workers.RUNNING.clear()
    refresh_owner_pause_tree('root')
    assert read_fence(root, 'root')['state'] == ('requested' if held else 'paused')
    _interrupted(root, 'root', origin={'source': 'owner_restart', 'reason': 'owner_restart', 'scope': 'single'})
    assert bool(conflicting_writers(queue, 'root')) is held
    ack = admit_continuation('root', action_nonce=NONCE)
    assert ack['ok'] and ack['held'] is held, ack
    assert admit_continuation('root', action_nonce=NONCE)['successor_task_id'] == ack['successor_task_id']


@pytest.mark.parametrize('case', ['nonrepo_diff', 'exit_zero', 'joined_timeout'])
def test_actual_local_completion_releases_all_control_consumers(tmp_path, monkeypatch, case):
    from ouroboros.task_results import load_task_result

    registry, queue, workers = _registry(tmp_path, monkeypatch)
    if case == 'nonrepo_diff':
        result = registry.execute_result("vcs_read", {"action": "diff", 'root': 'active_workspace'})
        assert result.code == 'GIT_ERROR'
    elif case == 'numeric_argument':
        result = registry.execute_result('query_code', {'op': 'symbols', 'limit': 'invalid'})
        assert result.status == 'error'
    else:
        program = {'exit_zero': 'pass', 'exit_nonzero': 'raise SystemExit(7)',
                   'joined_timeout': 'import time; time.sleep(30)'}[case]
        result = registry.execute_result('run_command', {'cmd': [sys.executable, '-c', program], 'timeout_sec': 1})
        assert result.code == {'exit_zero': 'OK', 'exit_nonzero': 'SHELL_EXIT_ERROR', 'joined_timeout': 'TOOL_TIMEOUT'}[case]
    assert not load_task_result(tmp_path, 'root').get('launch_handoffs')
    _assert_consumers(tmp_path, registry, queue, workers, False)


@pytest.mark.parametrize(("backend", "timeout", "split_drive"), [
    ('running', False, False),
    ('unreadable', False, True),
    ('running', True, False),
    ('completed', False, True),
])
def test_backend_receipt_owns_custody_after_local_handler_unwinds(tmp_path, monkeypatch, backend, timeout, split_drive):
    from ouroboros import workspace_executor as executor
    from ouroboros.task_results import load_task_result

    registry, queue, workers = _registry(tmp_path, monkeypatch, 'docker_exec')
    if split_drive:
        registry._ctx.drive_root = tmp_path / 'child-execution'
        registry._ctx.drive_root.mkdir()
        registry._ctx.budget_drive_root = tmp_path
    _docker(monkeypatch, backend=backend, timeout=timeout)
    monkeypatch.setattr(executor, 'kill_process_tree', lambda proc: proc.kill())
    result = registry.execute_result('run_command', {'cmd': ['backend-writer']})
    assert (result.code == 'TOOL_TIMEOUT') if timeout else (result.code != 'TOOL_ERROR'), result  # the command's own deadline
    assert not load_task_result(tmp_path, 'root').get('launch_handoffs')
    _assert_consumers(tmp_path, registry, queue, workers, backend != 'completed')
    records = executor._owned_process_records(tmp_path, 'foreground')
    assert bool(records) == (backend != 'completed')
    if records:
        assert records[0][1]['task_id'] == records[0][1]['root_task_id'] == 'root'
    if split_drive:
        assert not list((registry._ctx.drive_root / 'state' / 'workspace_executor_processes').glob('*.json'))


@pytest.mark.parametrize(("split_drive", "executor_kind", "command_probe", "refuse_stop"), [
    pytest.param(False, None, 'measured', True, id='False-None-measured'),
    pytest.param(False, None, 'changed', True, id='False-None-changed'),
    pytest.param(True, 'local', 'missing', False, id='True-local-missing'),
    pytest.param(False, None, 'measured', False, id='tracked-exit-observed'),
])
def test_exception_after_spawn_keeps_live_process_then_releases_after_join(
        tmp_path, monkeypatch, executor_kind, split_drive, command_probe, refuse_stop):
    from ouroboros.tools import shell_process
    from ouroboros.task_results import load_task_result
    from ouroboros.model_sleep import cold_blockers

    registry, queue, workers = _registry(tmp_path, monkeypatch, executor_kind)
    if split_drive:
        registry._ctx.drive_root = tmp_path / 'child-execution'
        registry._ctx.drive_root.mkdir()
        registry._ctx.budget_drive_root = tmp_path
    from ouroboros import workspace_executor as executor
    if command_probe != 'measured':  # the record holds no birth, or another process's
        birth = {} if command_probe == 'missing' else executor._host_fingerprint(os.getpid())
        monkeypatch.setattr(executor, '_host_fingerprint', lambda _pid: birth)
    original = subprocess.Popen
    owned, attempts = [], []
    stop_group = shell_process._kill_process_group

    def stop(proc, **kwargs):
        if any(proc is child for child in owned):
            attempts.append(proc)
            if refuse_stop:
                return False
        return stop_group(proc, **kwargs)

    monkeypatch.setattr(shell_process, '_kill_process_group', stop)

    def popen(cmd, **kw):
        proc = (shell_process.contained_popen(original, cmd, **kw)
                if executor_kind is None and (kw.get("start_new_session") or os.name == "nt")
                else original(cmd, **kw))
        if cmd == [sys.executable, '-c', 'import time; time.sleep(30)']:
            owned.append(proc)
            def fail(**_kwargs):
                if refuse_stop and attempts:
                    # The drain also fails to settle the live child. Keep its real poll and join.
                    raise subprocess.TimeoutExpired(cmd, _kwargs['timeout'])
                raise RuntimeError('host pipe read failed after spawn')
            proc.communicate = fail
        return proc
    monkeypatch.setattr(subprocess, 'Popen', popen)
    try:
        result = registry.execute_result('run_command', {'cmd': [sys.executable, '-c', 'import time; time.sleep(30)']})
        assert result.status == 'error'
        assert len(owned) == 1
        assert not load_task_result(tmp_path, 'root').get('launch_handoffs')
        if executor_kind is None:
            assert attempts == owned
        if executor_kind is None and not refuse_stop:
            assert owned[0].poll() is not None
            assert owned[0] not in shell_process._active_subprocesses
        else:
            assert owned[0].poll() is None
            assert any(b['kind'] == 'workspace_executor' for b in cold_blockers(registry._ctx))
            owned[0].kill()
            owned[0].wait(timeout=5)
        assert not cold_blockers(registry._ctx)
        _assert_consumers(tmp_path, registry, queue, workers, False)
    finally:
        for proc in owned:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=5)
            if proc in shell_process._active_subprocesses:
                assert shell_process.retire_tracked(proc)


@pytest.mark.parametrize('receipt_token', ['exact-token', 'other-token'])
def test_control_event_receipt_survives_unwind_and_reconciles_exact_identity(tmp_path, monkeypatch, receipt_token):
    """The move of this very work: its outcome is not seen in time, so the returned call still holds it."""
    from ouroboros.project_dialogue import append_chat_annotation
    from ouroboros.tools.control_events import _emit_and_wait_for_routing
    from ouroboros.task_results import load_task_result
    from ouroboros.model_sleep import cold_blockers

    registry, queue, workers = _registry(tmp_path, monkeypatch)
    registry._ctx.event_queue = None
    event = {'type': 'ensure_project_scope', 'task_id': 'root', 'routing_token': 'exact-token', 'project_id': 'room',
             'client_message_id': 'agent-steer:exact-token'}
    def body(ctx, **_kw):
        mode, receipt = _emit_and_wait_for_routing(ctx, event)
        assert mode == 'deferred' and receipt['status'] == 'unconfirmed'
        return 'OK'  # Business success cannot erase the pending host receipt.
    registry.override_handler('knowledge_read', body)
    registry.execute_result('knowledge_read', {'topic': 'x'})
    claim = next(iter(load_task_result(tmp_path, 'root').get('launch_handoffs', {}).values()))
    assert claim['state'] == 'returned' and claim['control_receipts'][0]['routing_token'] == 'exact-token'
    assert cold_blockers(registry._ctx)
    assert append_chat_annotation(tmp_path, 'agent-steer:exact-token', action='ensure_project_scope', target='room',
                                  status='delivered', routing_token=receipt_token)
    _assert_consumers(tmp_path, registry, queue, workers, receipt_token != 'exact-token')


@pytest.mark.parametrize('token, status, settled', [
    ('exact-token', 'scheduled', True), ('exact-token', 'not_started', True), ('exact-token', 'rejected', True),
    ('other-token', 'scheduled', False), ('exact-token', 'emitted', False)])
def test_a_dead_calls_start_is_settled_only_by_its_own_admission(tmp_path, token, status, settled):
    """Its owner died before the call returned, so nothing else says whether the start it may have sent took effect."""
    from ouroboros.task_results import write_task_result
    from ouroboros.tool_custody import claim_still_owns_effect

    write_task_result(tmp_path, 'promoted', {'scheduled': 'scheduled', 'emitted': 'requested'}.get(status, 'failed'),
                      promotion_admission={'status': status, 'routing_token': token})
    receipt = {'type': 'promote_chat_to_task', 'task_id': 'promoted', 'routing_token': 'exact-token', 'client_message_id': ''}
    assert claim_still_owns_effect(tmp_path, {'state': 'owner_dead', 'control_receipts': [receipt]}) is not settled


@pytest.mark.parametrize('token, persisted, owns', [
    ('exact-token', True, False), ('exact-token', False, True), ('other-token', True, True)])
def test_a_dead_calls_start_is_settled_by_its_row_in_the_saved_queue(tmp_path, token, persisted, owns):
    """Its receipt line never persisted (``routing_annotation_persist_failed``), but the exact token's row in the
    saved queue proves the placement (§6.7); without that proof an unconfirmed line still owns its effect."""
    from ouroboros.task_results import write_task_result
    from ouroboros.tool_custody import claim_still_owns_effect

    write_task_result(tmp_path, 'promoted', 'requested',
                      promotion_admission={'status': 'unconfirmed', 'reason': 'routing_annotation_persist_failed',
                                            'routing_token': token, 'queue_snapshot_persisted': persisted})
    receipt = {'type': 'promote_chat_to_task', 'task_id': 'promoted', 'routing_token': 'exact-token', 'client_message_id': ''}
    assert claim_still_owns_effect(tmp_path, {'state': 'owner_dead', 'control_receipts': [receipt]}) is owns


def test_a_returned_call_whose_start_is_only_queued_holds_no_consumer(tmp_path, monkeypatch):
    """The start answers for itself from its saved intent: the call that sent it blocks neither a sleep, a Pause nor a
    Continue while the supervisor has not reached it."""
    from ouroboros.tools.control_events import send_act
    from ouroboros.task_results import load_task_result
    from ouroboros.model_sleep import cold_blockers

    registry, queue, workers = _registry(tmp_path, monkeypatch)
    registry._ctx.event_queue = None
    event = {'type': 'promote_chat_to_task', 'task_id': 'promoted', 'routing_token': 'exact-token',
             'client_message_id': 'message', 'objective': 'child work'}
    registry.override_handler('knowledge_read', lambda ctx, **_kw: send_act(ctx, event)['status'])
    assert registry.execute_result('knowledge_read', {'topic': 'x'}).text == 'queued'
    assert not load_task_result(tmp_path, 'root').get('launch_handoffs')
    assert load_task_result(tmp_path, 'promoted')['promotion_admission']['status'] == 'emitted'
    assert not cold_blockers(registry._ctx)
    _assert_consumers(tmp_path, registry, queue, workers, False)


def test_logical_timeout_does_not_close_a_physically_running_handler(tmp_path, monkeypatch):
    from ouroboros.task_results import load_task_result
    from ouroboros.model_sleep import cold_blockers
    from ouroboros.tools.tool_result import ToolResult

    registry, _, _ = _registry(tmp_path, monkeypatch)
    entered, release = threading.Event(), threading.Event()
    def body(*_a, **_kw):
        entered.set()
        assert release.wait(5)
        return ToolResult(status='error', code='TOOL_ERROR', text='done',
                          meta={'operation_outcome': 'unknown', 'dynamic_provider': True})
    registry.override_handler('knowledge_read', body)
    thread = threading.Thread(target=registry.execute_result, args=('knowledge_read', {'topic': 'x'}))
    thread.start()
    try:
        assert entered.wait(5)
        thread.join(.01)  # Only the logical caller stopped waiting.
        assert thread.is_alive() and load_task_result(tmp_path, 'root').get('launch_handoffs', {})
        assert cold_blockers(registry._ctx)
    finally:
        release.set()
        thread.join(5)
    assert not thread.is_alive()
    assert not load_task_result(tmp_path, 'root').get('launch_handoffs', {})
    assert not cold_blockers(registry._ctx)


def _blocked_worker(root):
    from ouroboros.model_wait import task_model_wait_scope
    from ouroboros.tools.registry import ToolRegistry
    registry = ToolRegistry(repo_dir=root, drive_root=root)
    registry._ctx.task_id = registry._ctx.root_task_id = 'root'
    def body(*_a, **_kw):
        (root / 'inside').touch()
        time.sleep(120)
    registry.override_handler('knowledge_read', body)
    with task_model_wait_scope(task={'id': 'root', '_attempt': 3}, drive_root=root,
                               event_queue=None, worker_slot_held=True):
        registry.execute_result('knowledge_read', {'topic': 'x'})


@pytest.mark.parametrize('door', ['pool_restart', 'cancel_custody'])
def test_real_owner_restart_retires_exact_worker_invocation(tmp_path, monkeypatch, door):
    from ouroboros.task_results import load_task_result, write_task_result
    from supervisor import worker_pool_lifecycle
    from supervisor.continuation_admission import admit_continuation
    from tests.test_owner_continue import NONCE

    registry, queue, workers = _registry(tmp_path, monkeypatch)
    task = workers.RUNNING['root']['task']
    write_task_result(tmp_path, 'root', 'running', origin_message_text='Finish the report',
        origin_message_ref={'chat_id': 7, 'client_message_id': 'original'},
        billing_group={'billing_group_id': 'root', 'billing_group_limit_usd': 20.0,
            'billing_group_limit_source': 'initial_task_admission', 'billing_group_limit_revision': 'original'})
    task['_attempt'] = 3
    workers.RUNNING['root'].update(attempt=3, worker_id=0)
    child = multiprocessing.get_context('spawn').Process(target=_blocked_worker, args=(tmp_path,))
    child.start()
    try:
        slot = workers.Worker(0, child, stdqueue.Queue(), busy_task_id='root')
        monkeypatch.setattr(workers, 'WORKERS', {0: slot})
        worker_pool_lifecycle._measure_worker_births(workers.WORKERS)
        end = time.monotonic() + 20
        while not (tmp_path / 'inside').exists() and child.is_alive() and time.monotonic() < end:
            time.sleep(.02)
        assert (tmp_path / 'inside').exists()
        claim_id, before = next(iter(load_task_result(tmp_path, 'root').get('launch_handoffs', {}).items()))
        assert before['local_owner'] == {'pid': child.pid, 'process_birth': slot.process_birth, 'task_attempt': 3}
        monkeypatch.setattr(workers, '_reconcile_confirmed_dead_review_owner', lambda *_a: None)
        if door == 'pool_restart':
            assert workers.kill_workers(result_reason='Owner Restart', terminal_status='cancelled',
                                        stop_source='owner_restart', preserve_pending=True)
        else:
            from ouroboros.cancel_intents import request_cancel
            request_cancel(tmp_path, 'root', source='owner_restart', reason='Owner Restart')
            monkeypatch.setattr(workers, 'respawn_worker', lambda *_a, **_kw: False)
            assert queue.cancel_task_custody('root', deliver=False) == queue.CANCEL_CANCELLED
        child.join(5)
        assert not child.is_alive() and child.exitcode is not None
        from ouroboros import custody_owed
        assert custody_owed.drain() == 0, 'the door owed the retirement; the process that knows it writes it'
        row = load_task_result(tmp_path, 'root')
        assert not row.get('launch_handoffs', {})
        assert row['retired_tool_invocations'][claim_id]['effect_outcome'] == 'unknown'
        assert row['retired_tool_invocations'][claim_id]['replay_authorized'] is False
        observed = registry.execute_result('get_task_result', {'task_id': 'root'})
        assert claim_id in observed.text and 'unknown' in observed.text
        from ouroboros.tools.join_ledger import _child_result_sha256
        unchanged = registry.execute_result('get_task_result', {
            'task_id': 'root', 'known_result_sha256': _child_result_sha256(row)})
        assert claim_id in unchanged.text and 'unknown' in unchanged.text
        monkeypatch.setattr(workers, '_worker_pool_execution_state', lambda: {'available': True})
        ack = admit_continuation('root', action_nonce=NONCE)
        assert ack['ok'] and not ack['held'], ack
    finally:
        if child.is_alive():
            child.kill()
        child.join(5)
        child.close()


@pytest.mark.parametrize('outcome', ['returned_error', 'raised'])
def test_every_builtin_uses_the_same_actual_handler_lifetime_boundary(tmp_path, monkeypatch, outcome):
    from ouroboros.owner_pause import tool_handoff
    from ouroboros.task_results import load_task_result
    from ouroboros.tools.tool_result import ToolResult

    registry, _, _ = _registry(tmp_path, monkeypatch)
    names = tuple(registry._entries)
    invoked = []
    monkeypatch.setattr(registry, '_invalidate_advisory_if_worktree_changed', lambda *_a: None)
    for name in names:
        def body(*_a, **_kw):
            invoked.append(name)
            if outcome == 'raised':
                raise RuntimeError('handler really unwound')
            return ToolResult(status='error', code='TOOL_ERROR', text='business failed',
                              meta={'operation_outcome': 'unknown'})
        registry.override_handler(name, body)
        with tool_handoff(registry._ctx, name) as claim:
            registry._invoke_builtin_handler(name, registry._entries[name], {}, None, None, None, claim)
        assert not load_task_result(tmp_path, 'root').get('launch_handoffs'), name
    assert invoked == list(names) and len(names) > 100


@pytest.mark.parametrize('evidence', ['exact', 'wrong_birth', 'legacy'])
def test_death_retires_only_attributed_local_invocation(tmp_path, monkeypatch, evidence):
    import os
    from tests.test_worker_crash_retry import _reserved_job
    from ouroboros.model_wait import TaskModelWait
    from ouroboros.task_results import write_task_result, load_task_result
    from supervisor import workers, worker_health
    from supervisor.continuation_admission import conflicting_writers

    _registry(tmp_path, monkeypatch)
    job, _events = _reserved_job(tmp_path, monkeypatch, exitcode=-9, attempt=3)
    owner = TaskModelWait(task={'id': job['task_id'], '_attempt': 3}, drive_root=tmp_path,
                          event_queue=None, worker_slot_held=True)
    worker = job['worker']
    worker.proc.pid, worker.process_birth = os.getpid(), owner.answer_owner_birth
    identity = {'pid': os.getpid(), 'process_birth': owner.answer_owner_birth, 'task_attempt': 3}
    claim = {'tool': 'local', 'state': 'claimed', 'task_id': job['task_id'],
             'root_task_id': job['task_id'], 'local_owner': identity}
    if evidence == 'legacy':
        claim.pop('local_owner')
    elif evidence in {'wrong_birth', 'wrong_attempt', 'wrong_pid'}:
        field = {'wrong_birth': 'process_birth', 'wrong_attempt': 'task_attempt', 'wrong_pid': 'pid'}[evidence]
        identity[field] = 'foreign' if field == 'process_birth' else identity[field] + 1
    elif evidence == 'wrong_root':
        claim['root_task_id'] = 'other'
    elif evidence == 'live':
        worker.proc.is_alive.return_value = True
    elif evidence == 'unknown_exit':
        worker.proc.exitcode = None
    elif evidence == 'replaced_worker':
        workers.WORKERS[0] = object()
    elif evidence == 'replaced_meta':
        workers.RUNNING[job['task_id']] = dict(job['meta'])
    independent = {**claim, 'local_owner': {**identity, 'process_birth': 'independent'}}
    write_task_result(tmp_path, job['task_id'], 'running', root_task_id=job['task_id'],
                      launch_handoffs={'matching': claim, 'independent': independent})
    from ouroboros import custody_owed
    with workers._queue_lock:
        worker_health._retire_dead_model_consumers(job)
    assert load_task_result(tmp_path, job['task_id']).get('launch_handoffs', {}).get('matching') == claim, \
        'the queue-locked door only owes; nothing is written under the lock'
    custody_owed.drain()
    after = load_task_result(tmp_path, job['task_id'])
    # The joined Process proves THAT process ended: every claim it wrote retires, whatever task,
    # attempt, tree or slot; another pid or birth, a live or unjoined process, a legacy claim stay.
    assert ('matching' not in after.get('launch_handoffs', {})) == (
        evidence in {'exact', 'wrong_attempt', 'wrong_root', 'replaced_worker', 'replaced_meta'})
    assert after.get('launch_handoffs', {})['independent'] == independent
    workers.RUNNING.clear()
    from supervisor import queue
    assert any(x['kind'] == 'tool_handoff' for x in conflicting_writers(queue, job['task_id']))


def test_executor_census_reports_unreadable_directory(tmp_path, monkeypatch):
    import os
    from ouroboros.model_sleep import cold_blockers

    registry, _, _ = _registry(tmp_path, monkeypatch)
    folder = tmp_path / 'state' / 'workspace_executor_processes'
    assert not cold_blockers(registry._ctx)  # Absent custody store is empty.
    folder.mkdir(exist_ok=True)
    real_scan, real_list = os.scandir, os.listdir
    real_iterdir = type(folder).iterdir
    seen = []
    def denied_scan(path):
        seen.append(os.fspath(path))
        if os.fspath(path) == str(folder):
            raise PermissionError('custody directory unreadable')
        return real_scan(path)
    def denied_list(path):
        seen.append(os.fspath(path))
        if os.fspath(path) == str(folder):
            raise PermissionError('custody directory unreadable')
        return real_list(path)
    def denied_iterdir(path):
        if path == folder:
            raise PermissionError('custody directory unreadable')
        return real_iterdir(path)
    with monkeypatch.context() as patch:
        # Path.iterdir uses a captured accessor in Python 3.10; patch its public
        # seam too, so the same I/O failure reaches both supported implementations.
        patch.setattr(type(folder), 'iterdir', denied_iterdir)
        patch.setattr(os, 'scandir', denied_scan)
        patch.setattr(os, 'listdir', denied_list)
        blockers = cold_blockers(registry._ctx)
        assert any(row['kind'] == 'tree_custody_unreadable' and
                   'workspace_executor_custody_unreadable' in row['detail']
                   for row in blockers), (blockers, seen, str(folder))
    assert not cold_blockers(registry._ctx)  # Readable empty store still works.


@pytest.mark.parametrize("known", [False, True])
def test_effective_retry_read_keeps_predecessor_unknown_effect_history(tmp_path, known):
    from ouroboros.task_results import write_task_result, load_task_result
    from ouroboros.tool_custody import retire_process_invocations
    from ouroboros.tools.control_task_results import _get_task_result
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.join_ledger import _child_result_sha256

    claim = {"tool": "local-effect", "task_id": "old", "root_task_id": "old", "state": "claimed",
             "local_owner": {"pid": 880001, "process_birth": "owned", "task_attempt": 1}}
    write_task_result(tmp_path, "old", "running", root_task_id="old", launch_handoffs={"original-op": claim})
    retire_process_invocations(tmp_path, pid=880001, process_birth="owned")
    write_task_result(tmp_path, "new", "completed", result="Retry result", original_task_id="old",
                      timeout_retry_from="old", root_task_id="old")
    write_task_result(tmp_path, "old", "failed", reason_code="idle_timeout", superseded_by="new",
                      retry_task_id="new")
    assert "original-op" in load_task_result(tmp_path, "old")["retired_tool_invocations"]
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path)
    data = load_task_result(tmp_path, "new")
    result = _get_task_result(ctx, "old", **({"known_result_sha256": _child_result_sha256(data)} if known else {}))
    assert "original-op" in result and "external effects remain unknown" in result, result


@pytest.mark.parametrize('state, status, owns', [
    ('claimed', 'read', False), ('claimed', 'delivered', False), ('claimed', 'unconfirmed', True), ('claimed', None, True),
    ('returned', 'unconfirmed', False), ('returned', None, False)])
def test_a_notes_handoff_is_held_only_by_the_call_still_sending_it(tmp_path, state, status, owns):
    """A relayed message acknowledged as read settles its handoff; nothing is resent. A call that already answered holds
    nothing: the note was saved before it was sent, and that row answers for it."""
    from ouroboros.project_dialogue import append_chat_annotation
    from ouroboros.tool_custody import claim_still_owns_effect

    claim = {'state': state, 'control_receipts': [
        {'type': 'steer_task', 'task_id': '', 'client_message_id': 'quiz_answer:root:1', 'routing_token': 'relay-1'}]}
    if status is not None:
        append_chat_annotation(tmp_path, 'quiz_answer:root:1', action='steer_task', target='child',
                               status=status, routing_token='relay-1')
    assert claim_still_owns_effect(tmp_path, claim) is owns


def test_a_notes_relay_handoff_reads_its_own_rooms_receipt_between_two_same_id_messages(tmp_path, monkeypatch):
    """A note quoting two rooms' messages that share an id keys its receipt on one of them; its handoff keeps that
    room, so the later check reads that room's row and settles. A descriptor that names no room reads by id as before
    and, between two rooms, stays owned: no room is chosen for it."""
    from ouroboros import tool_custody
    from ouroboros.project_dialogue import append_chat_annotation

    claims = []
    monkeypatch.setattr(tool_custody, "_update_active_claim", lambda change: claims.append(change({})))
    relay = {"type": "steer_task", "relay_id": "relay-1", "routing_token": "relay-1", "chat_id": 42,
             "client_message_id": "owner-1", "target_task_id": "receiver"}
    tool_custody.record_control_handoff(relay)
    [descriptor] = claims[-1]["control_receipts"]
    assert descriptor["source_chat_id"] == 42
    for room, status in ((1, "unconfirmed"), (42, "delivered")):
        append_chat_annotation(tmp_path, "owner-1", source_chat_id=room, action="steer_task", target="receiver",
                               status=status, routing_token="relay-1")
    assert tool_custody.claim_still_owns_effect(tmp_path, {"control_receipts": [descriptor]}) is False
    unplaced = {key: value for key, value in descriptor.items() if key != "source_chat_id"}
    assert tool_custody.claim_still_owns_effect(tmp_path, {"control_receipts": [unplaced]}) is True
    tool_custody.record_control_handoff({**relay, "relay_id": "", "type": "steer_task"})  # an owner's own steer
    assert "source_chat_id" not in claims[-1]["control_receipts"][0]
