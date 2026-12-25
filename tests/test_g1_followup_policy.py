"""G1 through the published tool, schedule lifecycle, queue and final handoff."""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest
from tests.worker_pool_support import affirm_ready

from ouroboros.cancel_intents import request_cancel, active_intent
from ouroboros.task_results import write_task_result, load_task_result
from ouroboros.tools.followup import _handle_schedule_followup, _manage_schedules
from ouroboros.usage_admission import task_billing_fields
from supervisor import queue, queue_schedules as schedules
from supervisor.followup_policy import observed_store, record_restart
from tests._schedule_inputs import _gateway
from tests.test_schedule_followup import _ctx

ORIGIN = 'root-1'
BINDING = {'billing_group_id': ORIGIN, 'billing_group_limit_usd': 10.0,
           'billing_group_limit_source': 'initial_task_admission', 'billing_group_limit_revision': 'original-revision'}
DEADLINE = '2099-01-01T00:00:00+00:00'


@pytest.fixture
def world(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path)
    ctx.current_chat_id = 0
    ctx.task_metadata["resource_intent"] = {"kind": "system_repo"}
    root = ctx.drive_root
    queue.init(root)
    pending = []
    queue.init_queue_refs(pending, {}, {'value': 0})
    monkeypatch.setenv('TOTAL_BUDGET', '1000')
    write_task_result(root, ORIGIN, 'running', root_task_id=ORIGIN,
                      billing_group=BINDING, deadline_at=DEADLINE)
    return ctx, root, pending


def register(world, relation='related', **extra):
    ctx, root, _ = world
    result = _handle_schedule_followup(ctx, relation=relation, run_at='2000-01-01T00:00:00+00:00',
                                      objective='Original work', **extra)
    assert result.startswith('FOLLOWUP_SCHEDULED'), result
    return schedules.load_schedule_store(root)['tasks'][-1]


def row(root, sid):
    return next(r for r in schedules.load_schedule_store(root)['tasks'] if r['id'] == sid)


def stop(root):
    return request_cancel(root, ORIGIN, reason='Explicit Stop', source='http_single', requested_by='owner')


def restore(root, sid, hold, **extra):
    return queue.mutate_scheduled_task('restore', sid, reason='Reviewed this exact hold', actor='owner:test',
                                       drive_root=root, expected_hold_id=hold, **extra)


def test_new_relation_required_and_unrecorded_legacy_keeps_its_own_wallet_until_resolved(world):
    ctx, root, _ = world
    # New work must decide its relationship; the published producer never recorded one.
    assert 'followup_relation_required' in _handle_schedule_followup(ctx, objective='x', run_at=DEADLINE)
    legacy = {'id': 'legacy', 'source': 'task_followup', 'task': {'metadata': {'origin_task_id': ORIGIN}}}
    garbled = {'id': 'garbled', 'source': 'task_followup', 'followup_relation': {'kind': 'garbled'},
               'task': {'metadata': {'origin_task_id': ORIGIN}}}
    schedules._write_scheduled_tasks({'tasks': [legacy, garbled]}, root)
    queue.check_scheduled_tasks()
    assert not row(root, 'legacy').get('followup_hold'), 'no blanket hold merely for being published'
    assert 'followup_relation' not in row(root, 'legacy'), 'the relationship stays honestly unrecorded'
    assert row(root, 'garbled')['followup_hold']['reason'] == 'relationship_unknown'
    # Its fired task pays from its OWN root (the previous rule), never the origin's
    # cap or a template's forged group; a recorded but unreadable relationship
    # still acquires no wallet at all.
    task = {'id': 'legacy-fired', 'metadata': {'schedule_id': 'legacy', 'billing_group': BINDING}}
    result = task_billing_fields(task, task['id'], 999.0, root, pin_initial=True, persist_initial=False)
    assert (result['billing_group_id'], result['billing_group_limit_usd']) == ('legacy-fired', 999.0)
    garbled_task = {'id': 'garbled-fired', 'metadata': {'schedule_id': 'garbled'}}
    from ouroboros.usage_ledger import BillingAuthorityUnavailable
    with pytest.raises(BillingAuthorityUnavailable) as refused:
        task_billing_fields(garbled_task, 'garbled-fired', 999.0, root, pin_initial=True, persist_initial=False)
    assert (refused.value.kind, refused.value.cause) == ('refused', 'related_followup_unbound')
    assert load_task_result(root, task['id']) is None
    # Only an actual Stop holds it; its release then needs the relationship decision.
    stop(root)
    queue.check_scheduled_tasks()
    held = row(root, 'legacy')['followup_hold']['hold_id']
    result = restore(root, 'legacy', held)
    assert result['status'] == 'relationship_required'
    result = restore(root, 'legacy', held, relation='related')
    assert result['status'] == 'hold_released', result
    resolved = row(root, 'legacy')['followup_relation']
    assert resolved['billing_group'] == BINDING and resolved['deadline_at'] == DEADLINE
    assert task_billing_fields(task, task['id'], 999.0, root, persist_initial=False)['billing_group_id'] == ORIGIN


def test_a_refused_restore_leads_to_what_holds_the_schedule_and_to_what_is_missing(world):
    """``manage_schedules`` may be called with its fields never seen, so the refusal alone tells the way on."""
    ctx, root, _ = world
    schedules._write_scheduled_tasks({'tasks': [{'id': 'legacy', 'source': 'task_followup',
                                                 'task': {'metadata': {'origin_task_id': ORIGIN}}}]}, root)
    stop(root)
    queue.check_scheduled_tasks()

    def ask(**extra):
        return json.loads(_manage_schedules(ctx, action='restore', schedule_id='legacy', reason='go on', **extra))

    first = ask()
    assert first['status'] == 'stale_hold' and 'schedule.followup_hold in this answer' in first['detail']
    hold = first['schedule']['followup_hold']
    second = ask(expected_hold_id=hold['hold_id'])
    assert second['status'] == 'relationship_required' and 'pass relation too' in second['detail']
    assert ask(expected_hold_id=hold['hold_id'], relation='related')['status'] == 'hold_released'


def test_unknown_related_resolution_cannot_invent_missing_origin(world):
    _, root, _ = world
    queue.upsert_scheduled_task({'id': 'lost', 'source': 'task_followup',
                                'task': {'metadata': {'origin_task_id': 'lost-origin'}}}, drive_root=root)
    before = row(root, 'lost')
    # A collected origin records no Stop: the published row is not held, and its
    # template lineage survives normalization as host provenance.
    assert not before.get('followup_hold') and before['followup_origin']['task_id'] == 'lost-origin'
    result = restore(root, 'lost', '', relation='related')
    assert result['status'] == 'followup_origin_unavailable'
    assert row(root, 'lost') == before


def test_restart_marker_temporarily_fences_but_does_not_hold_healthy_schedules(world):
    _, root, pending = world
    related = register(world)
    from ouroboros.delegate_recovery import prepare_owner_restart, consume_owner_restart
    door = prepare_owner_restart(root, legacy=True)
    queue.check_scheduled_tasks()
    assert pending == []
    record_restart(root)
    consume_owner_restart(root, door)
    queue.check_scheduled_tasks()
    assert [task['metadata']['schedule_id'] for task in pending] == [related['id']]
    assert not row(root, related['id']).get('followup_hold')
    record_restart(root, new=True)
    assert not observed_store(root, schedules.load_schedule_store(root))['tasks'][0].get('followup_hold')


def test_idle_independent_watch_previews_settled_history_without_loading_its_body(world, monkeypatch):
    from supervisor import schedule_watch
    from supervisor.task_ownership import TaskOwnershipRead

    _, root, _ = world
    rows = []
    for status in ("completed", "scheduled"):
        tid = f"prior-{status}"
        write_task_result(root, tid, status)
        row = {"id": status, "enabled": True, "next_run_at": "", "last_task_id": tid,
               "last_outcome": {"task_id": tid, "report_only": False},
               "task": {"type": "task", "text": "Follow a change in this example"},
               "watch": {"arguments": {}, "binding": {"grant": "fixture"}},
               "trigger": {"type": "watch", "mode": "change", "label": status, "interval_minutes": 15,
                           "tool": "read_feed", "max_runs": 0},
               "followup_relation": {"kind": "independent"}}
        schedule_watch.observe(row, "baseline")
        rows.append(row)
    schedules._write_scheduled_tasks({"tasks": rows}, root)

    bodies, load = [], TaskOwnershipRead.load

    def watch_load(self, tid):
        bodies.append(tid)
        return load(self, tid)

    monkeypatch.setattr(TaskOwnershipRead, "load", watch_load)
    queue.check_scheduled_tasks()
    assert "prior-scheduled" in bodies  # unresolved status still gets a full receipt read
    assert "prior-completed" not in bodies

    # The settled body is skipped only while idle; a fresh firing needs its ordinary full receipt path.
    schedule_watch.observe(rows[0], "change")
    schedules._write_scheduled_tasks({"tasks": rows}, root)
    bodies.clear()
    queue.check_scheduled_tasks()
    assert "prior-completed" in bodies


@pytest.mark.parametrize(('top', 'nested'), [
    pytest.param({}, {'allowed_resources': {'network': False}}, id='metadata-resources'),
    pytest.param({'constraints': 'Read only'}, {'objective': 'Old assignment'}, id='metadata-objective'),
    pytest.param({'deadline_at': DEADLINE}, {'deadline_at': '2098-01-01T00:00:00+00:00'}, id='earlier-deadline'),
])
def test_edit_of_related_followup_keeps_both_contract_carriers_when_binding_deadline(world, top, nested):
    _, root, pending = world
    registered = register(world)
    objective, label = 'Check the reconciled ledger', 'Monthly ledger review'
    with _gateway(root) as client:
        response = client.post('/api/schedules', json={
            'id': registered['id'], 'trigger': registered['trigger'], 'task': {
                'text': objective, 'description': label,
                'task_contract': top, 'metadata': {'task_contract': nested},
            },
        })
    assert response.status_code == 200 and response.json()['ok'], response.text
    queue.check_scheduled_tasks()
    [task] = pending
    result = load_task_result(root, task['id'])
    receipt = result['schedule_admission']
    assert receipt['status'] == 'accepted'
    deadline = nested.get('deadline_at', DEADLINE)
    expected = {**nested, **top, 'objective': objective, 'deadline_at': deadline}
    for admitted in (task, receipt['task'], result):
        assert admitted['deadline_at'] == deadline
        assert {key: admitted['task_contract'].get(key) for key in expected} == expected
        assert admitted['description'] == label


def test_refused_restriction_audit_blocks_without_false_persisted_hold(world, monkeypatch):
    _, root, pending = world
    registered = register(world)
    stop(root)
    monkeypatch.setattr(schedules, '_audit_schedule_mutation', lambda **kw: False)
    queue.check_scheduled_tasks()
    assert pending == [] and not row(root, registered['id']).get('followup_hold')
    data = observed_store(root, schedules.load_schedule_store(root))
    projected = schedules.schedule_tool_projection(data)['tasks'][0]
    assert projected['status'] == 'held' and projected['hold_persisted'] is False


def test_group_scope_includes_sibling_and_original_late_charge(world):
    from ouroboros import usage_accounting as ua
    _, root, pending = world
    registered = register(world)
    queue.check_scheduled_tasks()
    [task] = pending
    fields = task_billing_fields(task, task['id'], 999.0, root)
    for who, amount in ((ORIGIN, 5.0), ('sibling', 5.0)):  # known spend reaches the group's $10
        with ua.usage_scope(ua.UsageScope(drive_root=root, task_id=who, root_task_id=who,
                                         source='test', root_limit_usd=10.0, **BINDING)):
            reservation = ua.reserve_attempt(ua.AttemptRequest(model='openai/gpt-5.2', provider='openai', reservation_usd=amount))
            ua.mark_dispatched(reservation)
            ua.settle_attempt(reservation, {}, cost_usd=amount, cost_final=True)
    with ua.usage_scope(ua.UsageScope(drive_root=root, task_id=task['id'], root_task_id=task['id'], source='test', **fields)):
        with pytest.raises(ua.BudgetExceeded):
            ua.reserve_attempt(ua.AttemptRequest(model='openai/gpt-5.2', provider='openai', reservation_usd=3.0))
    assert row(root, registered['id'])['followup_relation']['billing_group'] == BINDING


def test_public_enqueue_refuses_stop_after_prepare_and_independent_still_starts(world):
    _, root, pending = world
    related = register(world)
    independent = register(world, 'independent')
    prepared = queue._task_from_schedule(related)
    independent_task = queue._task_from_schedule(independent)
    stop(root)
    assert queue.enqueue_task(prepared)['_admission_blocked'] == 'followup_control_wait'
    assert not queue.enqueue_task(independent_task).get('_admission_blocked')
    assert [t['id'] for t in pending] == [independent_task['id']]


def test_no_speculative_release_and_existing_first_cause_does_not_hide_stop(world):
    _, root, _ = world
    registered = register(world)
    original = request_cancel(root, ORIGIN, reason='Earlier technical cause', source='timeout')
    later = stop(root)
    assert later['source'] == original['source'] == 'timeout'
    assert later['followup_stop']['source'] == 'http_single'
    # GET observes the restriction but has not produced a durable hold.
    observed = observed_store(root, schedules.load_schedule_store(root))['tasks'][0]
    assert not observed['hold_persisted']
    result = restore(root, registered['id'], observed['followup_hold']['hold_id'])
    assert result['status'] == 'hold_not_observed'
    assert row(root, registered['id'])['followup_hold']


@pytest.mark.parametrize(('action', 'phase', 'fresh_stop', 'attempted', 'changed'), [
    ('restore', 'intent', False, False, False),
    ('restore', 'intent', False, True, False),
    ('hold', 'intent', True, True, False),
    ('hold', 'outcome', True, True, True),
    ('restore', 'intent', True, True, True),
])
def test_exact_restore_reports_the_failed_audit_and_preserves_the_hold(
        world, monkeypatch, action, phase, fresh_stop, attempted, changed):
    from ouroboros import utils
    from tests._schedule_inputs import _events

    _, root, pending = world
    sid = register(world)['id']
    stop(root)
    queue.check_scheduled_tasks()
    original = row(root, sid)
    original_hold = original['followup_hold']['hold_id']
    path = root / 'state/scheduled_tasks.json'
    before = path.read_bytes(), path.stat().st_mtime_ns
    if fresh_stop:
        # A second Stop changes live authority while Activity still offers the old ID.
        stop(root)
    audit = utils.append_jsonl
    faults = []

    def lose_audit_receipt(target, event, **kwargs):
        if (event.get('type'), event.get('action'), event.get('phase')) != ('schedule_mutation', action, phase):
            return audit(target, event, **kwargs)
        faults.append(event)
        if attempted:
            assert audit(target, event, **kwargs)  # A complete row may already be visible.
        return False

    with _gateway(root) as client:
        def post(hold_id):
            response = client.post(f'/api/schedules/{sid}/action', json={
                'action': 'restore', 'reason': 'Review this hold', 'expected_hold_id': hold_id,
            })
            assert response.status_code == 200, response.text
            return response.json()

        with monkeypatch.context() as patch:
            patch.setattr(utils, 'append_jsonl', lose_audit_receipt)
            receipt = post(original_hold)
        [failed_event] = faults  # No replay of a possibly landed append.
        assert receipt['status'] == 'audit_unavailable' and receipt['ok'] is False
        assert receipt['changed'] is changed and 'release was not applied' in receipt['detail']
        assert receipt['audit'] == ('incomplete' if phase == 'outcome' else 'unconfirmed' if attempted else 'not_written')
        recorded = [e for e in _events(root) if e.get('operation_id') == failed_event['operation_id']]
        if attempted:
            assert receipt['operation_id'] == failed_event['operation_id'] and failed_event in recorded
        else:
            assert 'operation_id' not in receipt and recorded == []
        saved = row(root, sid)
        assert not saved.get('followup_released') and pending == []
        assert (saved['followup_hold']['hold_id'] != original_hold) is changed
        assert receipt['schedule']['followup_hold'] == saved['followup_hold']
        if changed:
            assert 'restriction refresh was saved' in receipt['detail']
        else:
            assert (path.read_bytes(), path.stat().st_mtime_ns) == before

        # After the write fault clears, a fresh Activity observation supplies the current hold ID.
        queue.check_scheduled_tasks()
        [listed] = client.get('/api/schedules').json()['tasks']
        assert listed['hold_persisted']
        restored = post(listed['followup_hold']['hold_id'])
    assert restored['ok'] and restored['status'] == 'hold_released' and restored['audit'] == 'recorded'
    assert restored['operation_id'] != failed_event['operation_id']
    assert [e['phase'] for e in _events(root) if e.get('operation_id') == restored['operation_id']] == ['intent', 'outcome']
    after = row(root, sid)
    assert 'followup_hold' not in after
    for key in ('enabled', 'task', 'followup_origin', 'followup_relation'):
        assert after[key] == original[key]


def test_failed_hold_persistence_and_restore_outcome_audit_are_honest(world, monkeypatch):
    _, root, pending = world
    registered = register(world)
    stop(root)
    real_write = schedules._write_scheduled_tasks
    monkeypatch.setattr(schedules, '_write_scheduled_tasks', lambda *a, **k: (_ for _ in ()).throw(OSError('disk refused')))
    queue.check_scheduled_tasks()
    assert pending == [] and not row(root, registered['id']).get('followup_hold')
    monkeypatch.setattr(schedules, '_write_scheduled_tasks', real_write)
    queue.check_scheduled_tasks()
    held = row(root, registered['id'])['followup_hold']['hold_id']
    audit = schedules._audit_schedule_mutation
    monkeypatch.setattr(schedules, '_audit_schedule_mutation', lambda **kw: False if kw['phase'] == 'outcome' else audit(**kw))
    response = _gateway(root).post(f"/api/schedules/{registered['id']}/action", json={
        'action': 'restore', 'reason': 'Review this hold', 'expected_hold_id': held,
    })
    assert response.status_code == 200, response.text
    result = response.json()
    assert result['changed'] and result['status'] == 'changed_audit_incomplete' and not result['ok']
    assert result['audit'] == 'incomplete' and result['operation_id']
    assert 'Exact future hold released' in result['detail'] and 'outcome was not confirmed' in result['detail']
    assert not row(root, registered['id']).get('followup_hold')


def test_related_final_handoff_success_is_bound_and_original_late_charge_still_counts(world, monkeypatch):
    from supervisor.worker_assignment import _claim_worker_launch
    from ouroboros import usage_accounting as ua
    _, root, pending = world
    register(world)
    queue.check_scheduled_tasks()
    [task] = pending
    sent = []
    worker = SimpleNamespace(in_q=SimpleNamespace(put=sent.append))
    assert _claim_worker_launch(queue, task, worker)
    assert sent == [task] and task['admitted_dispatch'] == 'possible'
    scope = dict(drive_root=root, root_task_id=ORIGIN, task_id=ORIGIN, root_limit_usd=100.0, source='test', **BINDING)
    with ua.usage_scope(ua.UsageScope(**scope)):
        old = ua.reserve_attempt(ua.AttemptRequest(model='openai/gpt-5.2', provider='openai', reservation_usd=1.0))
        ua.mark_dispatched(old)
    fields = task_billing_fields(task, task['id'], 100.0, root)
    with ua.usage_scope(ua.UsageScope(drive_root=root, root_task_id=task['id'], task_id=task['id'], source='test', **fields)):
        sibling = ua.reserve_attempt(ua.AttemptRequest(model='openai/gpt-5.2', provider='openai', reservation_usd=3.0))
        ua.mark_dispatched(sibling)
        ua.settle_attempt(sibling, {}, cost_usd=3.0, cost_final=True)
    # The original operation's late true cost exceeds its estimate.
    ua.settle_attempt(old, {}, cost_usd=7.0, cost_final=True)
    with ua.usage_scope(ua.UsageScope(drive_root=root, root_task_id=task['id'], task_id=task['id'], source='test', **fields)):
        with pytest.raises(ua.BudgetExceeded):
            ua.reserve_attempt(ua.AttemptRequest(model='openai/gpt-5.2', provider='openai', reservation_usd=0.1))


def test_completed_schedule_gc_preserves_host_group_for_late_accounting(world):
    _, root, pending = world
    register(world)
    queue.check_scheduled_tasks()
    [task] = pending
    write_task_result(root, task['id'], 'completed', result='Finished scheduled work')
    # Existing GC can discard history after completion; it must not reset money.
    schedules._write_scheduled_tasks({'tasks': []}, root)
    assert task_billing_fields({'id': task['id']}, task['id'], 999.0, root)['billing_group_id'] == ORIGIN
    assert task_billing_fields({'id': task['id']}, task['id'], 999.0, root)['billing_group_limit_usd'] == 10.0


def test_context_and_continue_expose_held_obligations_without_auto_release(world):
    from supervisor.schedule_view import digest
    from datetime import datetime, timezone
    from ouroboros.owner_continue import work_order_text
    _, root, _ = world
    registered = register(world)
    queue.check_scheduled_tasks()
    stop(root)
    queue.check_scheduled_tasks()
    view = digest(schedules.load_schedule_store(root)['tasks'], datetime.now(timezone.utc))
    assert not view['one_shots'] and view['attention'][0]['id'] == registered['id']
    assert view['attention'][0]['status'] == 'consumed' and view['attention'][0]['hold_persisted']
    text = work_order_text(ORIGIN, 'owner_restart', {}, deadline_at=DEADLINE)
    assert 'manage_schedules' in text and 'releases no hold: a held one does not fire until it is restored' in text and DEADLINE in text


def _assignment_world(world, monkeypatch, count=1):
    from tests._budget_pause_exact_helpers import _install_queue
    ctx, root, _ = world
    _, _, workers = _install_queue(root, monkeypatch)
    sent = []
    for wid in range(count):
        workers.WORKERS[wid] = affirm_ready(SimpleNamespace(wid=wid, busy_task_id=None,
            in_q=SimpleNamespace(put=lambda task, wid=wid: sent.append((wid, copy.deepcopy(task)))
                                 if task.get("type") != "worker_quiescence" else None)))
    return (ctx, root, workers.PENDING), workers, sent


@pytest.mark.parametrize('door', ['http', 'tool'])
def test_stop_action_retry_and_later_action_across_release(world, monkeypatch, door):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient
    from ouroboros.gateway.tasks import api_task_cancel
    from ouroboros.tools.join_ledger import _cancel_task
    from supervisor import owner_stop
    ctx, root, _ = world
    registered = register(world)
    sid = registered['id']
    queue.RUNNING[ORIGIN] = {'task': {'id': ORIGIN}, 'worker_id': 0}
    begun = []
    monkeypatch.setattr(owner_stop, 'begin_graceful_stop', begun.append)
    app = Starlette(routes=[Route('/api/tasks/{task_id}/cancel', api_task_cancel, methods=['POST'])])
    with TestClient(app) as client:
        def cancel(action_id):
            if door == 'http':
                reply = client.post(f'/api/tasks/{ORIGIN}/cancel', json={
                    'stop_policy': 'finalize_then_cancel', 'stop_action_id': action_id})
                assert reply.status_code == 202, reply.text
                return reply.json()
            return _cancel_task(ctx, ORIGIN, reason='Stop this work', stop_action_id=action_id)
        cancel('one-action')  # Its response is lost to the caller.
        first = active_intent(root, ORIGIN)
        queue.check_scheduled_tasks()
        assert restore(root, sid, row(root, sid)['followup_hold']['hold_id'])['ok']
        cancel('one-action')
        replay = active_intent(root, ORIGIN)
        assert replay['request_id'] == first['request_id']
        assert replay['followup_stop'] == first['followup_stop']
        assert not observed_store(root, schedules.load_schedule_store(root))['tasks'][0].get('followup_hold')
        cancel('later-action')
        later = active_intent(root, ORIGIN)
        assert later['request_id'] == first['request_id']
        assert later['followup_stop']['control_id'] != first['followup_stop']['control_id']
        queue.check_scheduled_tasks()
        assert restore(root, sid, row(root, sid)['followup_hold']['hold_id'])['ok']
        cancel('one-action')  # Delayed older replay must not replace the later control.
        assert active_intent(root, ORIGIN)['followup_stop'] == later['followup_stop']
        assert not observed_store(root, schedules.load_schedule_store(root))['tasks'][0].get('followup_hold')


@pytest.mark.parametrize('case', ['restored', 'later_press', 'legacy_before_first_scan'])
def test_restored_followup_stays_released_after_retry_cancel_publication(world, monkeypatch, case):
    from ouroboros.gateway.tasks import _record_stop
    from supervisor import task_lifecycle, terminal_delivery, workers
    from tests._cancel_intents_shared import _CaptureQueue, _write_root_retry_pair, stub_worker_retirement

    _, root, pending = world
    sid = register(world)['id']
    physical = 'running-retry'
    _write_root_retry_pair(root, ORIGIN, physical, new_status='running')
    write_task_result(root, ORIGIN, 'interrupted', chat_id=77)
    write_task_result(root, physical, 'running', chat_id=77)
    task = {'id': physical, 'type': 'task', 'chat_id': 77, 'depth': 0, 'root_task_id': ORIGIN,
            'parent_task_id': '', 'delegation_role': 'root', 'original_task_id': ORIGIN,
            'timeout_retry_from': ORIGIN, '_attempt': 2}
    state = {'alive': True}
    proc = SimpleNamespace(pid=None, is_alive=lambda: state['alive'],
                           terminate=lambda: state.update(alive=False), join=lambda **_: None)
    stub_worker_retirement(queue, workers, monkeypatch)
    monkeypatch.setattr(workers, 'WORKERS', {7: SimpleNamespace(wid=7, busy_task_id=physical, proc=proc, reaping=False)})
    monkeypatch.setattr(task_lifecycle, 'CANCELLED_ROOT_FENCES', {})
    monkeypatch.setattr(task_lifecycle, '_ACTIVE_CASCADE_FENCES', {})
    bus = _CaptureQueue()
    monkeypatch.setattr(workers, 'get_event_q', lambda *, create=True: bus)
    queue.RUNNING[physical] = {'task': task, 'worker_id': 7, 'attempt': 2}

    single = request_cancel(root, ORIGIN, source='agent_tool', stop_action_id='single')
    widened = _record_stop(ORIGIN, cascade=True, stop_action_id='widen')
    assert (single['task_id'], widened['task_id'], widened['request_id']) == (physical, ORIGIN, single['request_id'])
    key = 'stop:' + ORIGIN
    if case == 'legacy_before_first_scan':
        # The released v7.4.5 intent had the request id and source, but no followup_stop.
        path = root / 'state' / 'cancel_intents.json'
        legacy = json.loads(path.read_text())
        legacy['intents'][ORIGIN].pop('followup_stop')
        path.write_text(json.dumps(legacy), encoding='utf-8')
        assert not row(root, sid).get('followup_hold')
    else:
        queue.check_scheduled_tasks()
        held = row(root, sid)['followup_hold']
        assert held['controls'] == {key: widened['followup_stop']['control_id']}
        assert restore(root, sid, held['hold_id'])['status'] == 'hold_released'
        assert not pending and load_task_result(root, physical)['status'] == 'running'
        assert not observed_store(root, schedules.load_schedule_store(root))['tasks'][0].get('followup_hold')

    if case == 'later_press':
        later = _record_stop(physical, cascade=False, stop_action_id='later')
        assert later['request_id'] == widened['request_id']
        assert later['followup_stop']['control_id'] != widened['followup_stop']['control_id']

    assert task_lifecycle.cancel_task_by_id(ORIGIN)
    stored = load_task_result(root, physical, strict=True)
    assert (stored['status'], stored['cancel_origin']['source'], stored['cancel_origin']['request_id']) == (
        'cancelled', 'agent_tool', single['request_id'])
    assert not stored.get('parent_decision') and not active_intent(root, ORIGIN, strict=True)
    owed, = terminal_delivery.pending_deliveries(root, strict=True)
    assert owed['delivery_id'] == f"cascade:{ORIGIN}:{single['request_id']}"
    view = observed_store(root, schedules.load_schedule_store(root))['tasks'][0]
    if case == 'legacy_before_first_scan':
        assert view.get('followup_hold', {}).get('controls') == {key: single['request_id']}
        original = load_task_result(root, ORIGIN, strict=True)
        assert original['status'] == 'interrupted' and original['followup_stop']['control_id'] == single['request_id']
        queue.check_scheduled_tasks()
        assert not pending
        assert restore(root, sid, row(root, sid)['followup_hold']['hold_id'])['status'] == 'hold_released'
    elif case == 'later_press':
        assert view['followup_hold']['controls'] == {key: later['followup_stop']['control_id']}
        queue.check_scheduled_tasks()
        assert not pending
        assert restore(root, sid, row(root, sid)['followup_hold']['hold_id'])['status'] == 'hold_released'
    else:
        assert not view.get('followup_hold')

    queue.check_scheduled_tasks()
    [fired] = pending
    assert fired['metadata']['schedule_id'] == sid
    assert fired['metadata']['billing_group'] == BINDING and fired['deadline_at'] == DEADLINE
    assert not row(root, sid).get('followup_hold')


@pytest.mark.parametrize('physical, answer, later_press', [
    ('a-retry', True, False), ('z-retry', False, False),
    ('a-retry', False, True), ('z-retry', True, True),
], ids=['completed', 'failed', 'failed_later_stop', 'completed_later_stop'])
def test_restore_before_retry_wrap_up_publication(world, monkeypatch, physical, answer, later_press):
    from ouroboros import agent_task_pipeline as pipeline
    from ouroboros.cancel_intents import settle_intent
    from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION as OWNER_STOP
    from tests._cancel_intents_shared import _write_root_retry_pair

    _, root, pending = world
    sid = register(world)['id']
    _write_root_retry_pair(root, ORIGIN, physical, new_status='running')
    intent = request_cancel(root, ORIGIN, source='http_graceful', scope='cascade', requested_by='owner',
                            requested_stop_policy='finalize_then_cancel', stop_action_id='wrap')
    key, rid = 'stop:' + ORIGIN, intent['request_id']
    queue.check_scheduled_tasks()
    hold = row(root, sid)['followup_hold']
    assert hold['controls'] == {key: intent['followup_stop']['control_id']}
    assert restore(root, sid, hold['hold_id'])['status'] == 'hold_released'
    assert load_task_result(root, physical)['status'] == 'running'

    # Drive the real worker finalization/storage seam, with an already selected answer or fallback.
    monkeypatch.setattr(pipeline, '_run_post_task_processing_async', lambda *a, **k: None)
    task = {'id': physical, 'type': 'task', 'chat_id': 1, 'root_task_id': ORIGIN, 'parent_task_id': '',
            'delegation_role': 'root', 'original_task_id': ORIGIN, 'timeout_retry_from': ORIGIN, '_attempt': 2}
    usage = {'rounds': 3, 'execution_status': 'failed', 'reason_code': OWNER_STOP}
    if answer:
        usage['_best_effort_extracted'] = True
    trace = {'tool_calls': [], 'reasoning_notes': []}
    pipeline.emit_task_results(SimpleNamespace(drive_root=root, repo_dir=root), None, None, [], task,
                               'Wrap up answer' if answer else 'No answer before Stop', usage, trace, 0.0,
                               root / 'logs', ctx=SimpleNamespace(_skip_post_task_synthesis=True))
    result = load_task_result(root, physical, strict=True)
    assert result['status'] == ('completed' if answer else 'failed') and result['cancel_origin']['request_id'] == rid
    assert not pending
    # Even before the intent retires, the newly published copy cannot leave a hold under the physical key.
    assert not observed_store(root, schedules.load_schedule_store(root))['tasks'][0].get('followup_hold')
    assert result['cancel_origin_copy'] == {'task_id': ORIGIN, 'request_id': rid}
    if later_press:
        latest = request_cancel(root, physical, source='http_single', requested_by='owner', stop_action_id='later')
        assert latest['task_id'] == ORIGIN and latest['request_id'] == rid
        assert latest['followup_stop']['control_id'] != intent['followup_stop']['control_id']
    assert settle_intent(root, ORIGIN, outcome='already_settled', request_id=rid, allow_cascade_scope=True)
    assert not active_intent(root, ORIGIN, strict=True)
    # Rebuild the runtime queue over the same on-disk schedule and result records.
    queue.init(root)
    pending = []
    queue.init_queue_refs(pending, {}, {'value': 0})
    queue.check_scheduled_tasks()
    if later_press:
        held = row(root, sid)['followup_hold']
        assert not pending and held['controls'] == {key: latest['followup_stop']['control_id']}
        assert restore(root, sid, hold['hold_id'])['status'] == 'stale_hold'
        assert restore(root, sid, held['hold_id'])['status'] == 'hold_released'
        queue.check_scheduled_tasks()
    assert [task['metadata']['schedule_id'] for task in pending] == [sid]


def test_saved_retry_copy_preserves_logical_legacy_stop_and_independent_leaf_control(world):
    from tests._cancel_intents_shared import _write_root_retry_pair

    _, root, pending = world
    sid = register(world)['id']
    physical = 'a-retry-before-logical-key'
    _write_root_retry_pair(root, ORIGIN, physical, new_status='running')
    # Retained state from a body that wrote the copy but retired the old intent without its control.
    write_task_result(root, physical, 'cancelled',
                      cancel_origin={'source': 'agent_tool', 'scope': 'cascade', 'request_id': 'old-request'},
                      cancel_origin_copy={'task_id': ORIGIN, 'request_id': 'old-request'})
    separate = request_cancel(root, physical, source='http_single', allow_settled_target=True,
                              stop_action_id='independent')
    assert separate['task_id'] == physical
    queue.check_scheduled_tasks()
    assert not pending
    hold = row(root, sid)['followup_hold']
    assert hold['controls'] == {'stop:' + ORIGIN: 'old-request',
                                'stop:' + physical: separate['followup_stop']['control_id']}
    assert restore(root, sid, hold['hold_id'])['status'] == 'hold_released'
    queue.check_scheduled_tasks()
    assert [task['metadata']['schedule_id'] for task in pending] == [sid]


def test_retry_copy_without_reciprocal_pair_defers_instead_of_releasing(world):
    from tests._cancel_intents_shared import _write_root_retry_pair

    _, root, pending = world
    sid = register(world)['id']
    physical = 'broken-retry-pair'
    _write_root_retry_pair(root, ORIGIN, physical, new_status='running')
    write_task_result(root, physical, 'cancelled', supersedes_task_id='unrelated-root',
                      cancel_origin={'source': 'agent_tool', 'scope': 'cascade', 'request_id': 'old-request'},
                      cancel_origin_copy={'task_id': ORIGIN, 'request_id': 'old-request'})
    queue.check_scheduled_tasks()
    assert not pending
    assert row(root, sid)['followup_wait'] == 'followup_authority_unavailable'


@pytest.mark.parametrize('copy_proof', [{}, {'task_id': ORIGIN, 'request_id': 'an-older-stop'}],
                         ids=['legacy', 'other_request'])
def test_independent_retry_cancel_origin_still_holds_followup(world, copy_proof):
    from tests._cancel_intents_shared import _write_root_retry_pair

    _, root, pending = world
    sid = register(world)['id']
    physical = 'cancelled-retry'
    _write_root_retry_pair(root, ORIGIN, physical, new_status='running')
    write_task_result(root, physical, 'cancelled',
                      cancel_origin={'source': 'agent_tool', 'scope': 'cascade', 'request_id': 'legacy-stop'},
                      **({'cancel_origin_copy': copy_proof} if copy_proof else {}))
    queue.check_scheduled_tasks()
    assert not pending
    assert row(root, sid)['followup_hold']['controls'] == {'stop:' + physical: 'legacy-stop'}


def test_a_watch_answer_from_before_a_stop_starts_nothing_after_its_exact_release(world):
    """Kernel r3 #16: the persisted Stop hold and the owner's exact release each move a watch's revision in that same
    write, so an answer read before the Stop starts nothing after the release; a fresh read after it does."""
    import datetime

    from ouroboros.schedule_contract import normalize_watch
    from supervisor import schedule_watch as watch
    from supervisor.followup_policy import refresh_policy

    _, root, _ = world
    sid = register(world)['id']
    now = datetime.datetime.now(datetime.timezone.utc)

    def answer(observed):
        return {'state': 'ready', 'observed_at': observed.isoformat(),
                'valid_until': (observed + datetime.timedelta(minutes=5)).isoformat(),
                'windows': [{'key': '1' * 32, 'due_at': (now - datetime.timedelta(minutes=1)).isoformat(),
                             'not_after': (now + datetime.timedelta(hours=1)).isoformat()}]}

    def change(edit):
        data = schedules.load_schedule_store(root)
        edit(next(r for r in data['tasks'] if r['id'] == sid))
        schedules._write_scheduled_tasks(data, root)

    def as_watch(record):
        wanted = normalize_watch({'tool': 'read_feed', 'arguments': {'box': 'b'}, 'label': 'Meetings to prepare for',
                                  'interval_minutes': 15, 'mode': 'windows', 'max_runs': 0})
        record.update(trigger=wanted['trigger'], watch={'arguments': wanted['arguments'], 'binding': {'grant': 'g'}},
                      next_run_at='')
        watch.observe(record, answer(now - datetime.timedelta(seconds=1)))

    def refresh():
        data = schedules.load_schedule_store(root)
        refresh_policy(root, data, next(r for r in data['tasks'] if r['id'] == sid))

    change(as_watch)
    assert watch.due_at(row(root, sid)), 'a window read before the Stop is due'
    stop(root)
    refresh()
    held = row(root, sid)
    assert held['followup_hold'] and held['watch_state']['control'] == 1 and not watch.due_at(held)
    assert restore(root, sid, held['followup_hold']['hold_id'])['status'] == 'hold_released'
    released = row(root, sid)
    assert not released.get('followup_hold') and released['watch_state']['control'] == 2
    assert not watch.due_at(released), 'the answer read before the Stop starts nothing after its release'
    refresh()
    assert row(root, sid)['watch_state']['control'] == 2, 'an unchanged restriction writes nothing'
    change(lambda record: watch.observe(record, answer(datetime.datetime.now(datetime.timezone.utc))))
    assert watch.due_at(row(root, sid)), 'a fresh read after the release counts'
