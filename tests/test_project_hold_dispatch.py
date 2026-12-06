"""Project recovery must distinguish accepted custody from possible worker dispatch."""
import copy

import pytest

from ouroboros.task_results import load_task_result
from supervisor import queue, workers
from tests.test_pending_deadline_continuations import expiry  # noqa: F401
from tests.test_project_hold_recovery import accepted, restore_unreadable, resume_after_app_stop, worker
from tests.test_swarm_host_admission import host  # noqa: F401



def test_failed_running_mirror_and_stale_pending_snapshot_cannot_replay(host, tmp_path, monkeypatch):  # noqa: F811
    from supervisor import worker_assignment

    accepted(host, tmp_path)
    assert queue.persist_queue_snapshot()
    old_snapshot = queue.QUEUE_SNAPSHOT_PATH.read_bytes()
    sent = worker(host, monkeypatch)
    monkeypatch.setattr(worker_assignment, '_mirror_assigned_running_status', lambda _task: None)
    # Physical handoff succeeds; then the process dies before replacing PENDING.
    persist = queue.persist_queue_snapshot
    with monkeypatch.context() as patch:
        patch.setattr(queue, 'persist_queue_snapshot', lambda **kw:
                      False if kw.get('reason') == 'assign_task' else persist(**kw))
        workers.assign_tasks()
    assert [row['id'] for row in sent] == ['held']
    stored = load_task_result(host.root, 'held')
    assert stored['status'] == 'scheduled' and not stored.get('started_at')
    assert stored['admitted_dispatch'] == 'possible'
    queue.RUNNING.clear()
    workers.WORKERS[0].busy_task_id = None
    queue.QUEUE_SNAPSHOT_PATH.write_bytes(old_snapshot)
    queue.restore_pending_from_snapshot()
    # Force the Project outage/recovery composition over that stale row.
    path, original = restore_unreadable(host)
    path.write_bytes(original)
    workers.assign_tasks()
    assert len(sent) == 1
    assert host.pending[0]['_project_admission_restore_hold']


@pytest.mark.parametrize('boundary', ['snapshot', 'snapshot_none', 'readback'])
def test_failed_pre_handoff_proof_never_sends(host, tmp_path, monkeypatch, boundary):  # noqa: F811
    from supervisor import task_admission

    accepted(host, tmp_path)
    sent = worker(host, monkeypatch)
    with monkeypatch.context() as patch:
        if boundary in {'snapshot', 'snapshot_none'}:
            patch.setattr(queue, 'persist_queue_snapshot', lambda **_kw: False if boundary == 'snapshot' else None)
        elif boundary == 'result_false':
            patch.setattr(task_admission, 'write_task_result', lambda *_a, **_kw: False)
        else:
            def unavailable(*_a, **_kw):
                raise OSError('synthetic pre-handoff failure')
            patch.setattr(task_admission, 'write_task_result' if boundary == 'result_raise'
                          else 'load_task_result', unavailable)
        workers.assign_tasks()
    # A refused claim snapshot sent nothing and keeps its never-sent fact (Batch4:
    # reserved-but-unsent work is not sent); a failed later proof keeps 'possible'.
    assert not sent and host.pending[0]['admitted_dispatch'] == ('none' if boundary.startswith('snapshot') else 'possible')
    assert 'held' not in queue.RUNNING
    # This process still owns the unhanded row; its normal assignment can retry
    # persistence. A restored row below has no such local custody proof.
    workers.assign_tasks()
    assert [row['id'] for row in sent] == ['held']


@pytest.mark.parametrize('proof', ['absent', None, ['malformed']])
def test_legacy_or_unknown_dispatch_does_not_backfill_on_restore(host, tmp_path, monkeypatch, proof):  # noqa: F811
    import json

    accepted(host, tmp_path)
    row = host.pending[0]
    if proof == 'absent':
        row.pop('admitted_dispatch', None)
    else:
        row['admitted_dispatch'] = proof
    sent = worker(host, monkeypatch)
    for _ in range(2):
        assert queue.persist_queue_snapshot()
        host.pending.clear()
        queue.restore_pending_from_snapshot()
        workers.assign_tasks()
        assert not sent and host.pending[0]['_project_admission_restore_hold']
        saved = json.loads(queue.QUEUE_SNAPSHOT_PATH.read_text(encoding="utf-8"))['pending'][0]['task']
        if proof == 'absent':
            assert 'admitted_dispatch' not in saved
        else:
            assert saved['admitted_dispatch'] == proof
    assert 'automatic recovery is not authorized' in host.pending[0]['_project_admission_restore_hold']['detail']
    assert host.pending[0]['_project_admission_restore_hold']['reason'] == 'project_dispatch_unconfirmed'


@pytest.mark.parametrize('basis', ['absent', None, 'incomplete', 'legacy'])
def test_unknown_original_identity_never_recaptures_today(host, tmp_path, monkeypatch, basis):  # noqa: F811
    accepted(host, tmp_path)
    path, original = restore_unreadable(host)
    row = host.pending[0]
    if basis == 'absent':
        row.pop('_project_admission')
    elif basis == 'legacy':
        row['_project_admission']['legacy_basis'] = True
    elif basis == 'incomplete':
        row['_project_admission']['project'].pop('created_at')
    else:
        row['_project_admission'] = basis
    before = copy.deepcopy(row)
    path.write_bytes(original)
    sent = worker(host, monkeypatch)
    workers.assign_tasks()
    assert not sent
    assert row.get('_project_admission') == before.get('_project_admission')
    assert 'original Project identity' in row['_project_admission_restore_hold']['detail']
    assert 'automatic recovery is not authorized' in row['_project_admission_restore_hold']['detail']
    # Told apart from a read that is retried: nothing on record proves it, now or later.
    assert row['_project_admission_restore_hold']['reason'] == 'project_assignment_unproven'


@pytest.mark.parametrize('outage', [False, True])
def test_retry_owner_admits_but_unknown_handoff_cannot_auto_release(host, tmp_path, monkeypatch, outage):  # noqa: F811
    """The same-id crash retry: its owner admits it, an unknown no-dispatch handoff never auto-releases."""
    from ouroboros.task_results import write_task_result
    from supervisor import worker_health
    from tests.test_worker_crash_retry import _make_worker

    task = accepted(host, tmp_path)
    host.pending.clear()
    write_task_result(host.root, 'held', 'running')
    dead = _make_worker(busy_task_id='held', exitcode=1)
    dead.reaping = True
    workers.WORKERS[0] = dead
    meta = {'task': task, 'attempt': 1, 'worker_id': 0}
    queue.RUNNING['held'] = meta
    monkeypatch.setattr(workers, 'QUEUE_MAX_RETRIES', 1)
    monkeypatch.setattr(workers, 'reconstruct_task_cost', lambda *_a, **_kw: {})
    monkeypatch.setattr(workers, 'respawn_worker', lambda *_a: None)
    job = dict(worker=dead, task_id='held', task=task, meta=meta, worker_id=0,
               exitcode=1, attempt=1, drive_root=str(host.root))
    worker_health._recover_crashed_task_without_terminal(job, queue)
    assert len(host.pending) == 1
    assert host.pending[0]['admitted_dispatch'] == 'possible'
    sent = worker(host, monkeypatch)
    if outage:
        path, original = restore_unreadable(host)
        path.write_bytes(original)
    workers.assign_tasks()
    if outage:
        assert not sent and host.pending[0]['_project_admission_restore_hold']
        assert 'no-dispatch evidence is unconfirmed' in host.pending[0]['_project_admission_restore_hold']['detail']
    else:
        assert [row['id'] for row in sent] == ['held']


@pytest.mark.parametrize('change', ['chat_id', 'created_at', 'routing_incarnation',
                                  'routing_generation', 'working_dir'])
@pytest.mark.parametrize('frozen', [False, True])
def test_hold_keeps_identity_and_frozen_prepared_resource(host, tmp_path, monkeypatch, change, frozen):  # noqa: F811
    import json

    task = accepted(host, tmp_path)
    task['_project_admission']['frozen'] = frozen
    prepared = copy.deepcopy(task)
    path, original = restore_unreadable(host)
    data = json.loads(original)
    row = data['projects'][0]
    row[change] = row.get(change, 0) + 1 if change in {'chat_id', 'routing_generation'} else 'changed'
    path.write_text(json.dumps(data), encoding="utf-8")
    sent = worker(host, monkeypatch)
    if frozen and change in {'routing_generation', 'working_dir'}:
        resume_after_app_stop(host, 'held')
    workers.assign_tasks()
    if frozen and change in {'routing_generation', 'working_dir'}:
        assert [row['id'] for row in sent] == ['held']
        for key in ('_project_admission', 'workspace_root', 'drive_root', 'text'):
            assert sent[0][key] == prepared[key]
    else:
        assert not sent and host.pending[0]['_terminalization_retry']


def test_benign_activity_keeps_full_tuple_and_prepared_resource(host, tmp_path, monkeypatch):  # noqa: F811
    from ouroboros import projects_registry as registry

    prepared = copy.deepcopy(accepted(host, tmp_path))
    path, original = restore_unreadable(host)
    path.write_bytes(original)
    registry.update_project(host.root, 'target', name='Renamed')
    registry.create_project(host.root, 'neighbour')
    sent = worker(host, monkeypatch)
    workers.assign_tasks()
    assert not sent, 'registry recovery alone must not release work held after Quit/crash'
    resume_after_app_stop(host, 'held')
    workers.assign_tasks()
    assert [row['id'] for row in sent] == ['held']
    assert sent[0]['workspace_root'] == prepared['workspace_root']
    assert sent[0]['_project_admission'] == prepared['_project_admission']
    assert load_task_result(host.root, 'held')['status'] == 'running'


def test_a_schedule_receipt_read_as_possible_holds_its_row_as_unconfirmed_past_its_deadline(
        host, tmp_path, monkeypatch):  # noqa: F811
    """A held schedule-born row whose own accepted receipt says a handoff may have happened is promised no start by
    a reread: revalidation names the unconfirmed dispatch (``project_dispatch_unconfirmed``, not a lookup it retries),
    and past its deadline the row keeps that custody instead of expiring (``pending_deadline_expirable``)."""
    from ouroboros.project_admission import project_hold_fact
    from ouroboros.task_results import write_task_result
    from supervisor.queue_timeouts import pending_deadline_expirable

    task = accepted(host, tmp_path)
    task["metadata"] = {"schedule_occurrence": {"schedule_id": "schedule", "token": "original"}}
    # Its own receipt, alone in saying "possible": the row and the stored result keep no-dispatch marks.
    write_task_result(host.root, "held", "scheduled", admitted_dispatch="none", schedule_admission={
        "token": "original", "schedule_id": "schedule", "status": "accepted", "dispatch": "possible",
        "task": copy.deepcopy(task)})
    path, original = restore_unreadable(host)
    [held] = host.pending
    assert held["_project_admission_restore_hold"]["reason"] == "project_routing_fence_lookup_failed"
    held["admitted_dispatch"] = "none"
    sent = worker(host, monkeypatch)
    path.write_bytes(original)
    workers.assign_tasks()
    assert held["_project_admission_restore_hold"]["reason"] == "project_dispatch_unconfirmed"
    assert project_hold_fact(held)["label"] == "Waiting: previous run unconfirmed"
    held["deadline_at"] = "2000-01-01T00:00:00Z"
    assert not pending_deadline_expirable(held)
    for _ in range(2):
        queue.enforce_task_timeouts()
        workers.assign_tasks()
    assert not sent and host.pending == [held] and held.get("_terminalization_retry") is None
    assert held["_project_admission_restore_hold"]["reason"] == "project_dispatch_unconfirmed"
    assert load_task_result(host.root, "held")["status"] == "scheduled"


def test_a_deadline_met_while_its_first_lookup_still_fails_never_ends_a_schedule_that_may_have_run(
        host, tmp_path, monkeypatch, expiry):  # noqa: F811
    """The same receipt, met by its deadline while the hold its restore gave it is still a lookup that fails (the
    Project records torn): the row's own no-dispatch marks alone once let the deadline fail it
    (``pending_deadline_expirable``). Neither the timeout reaper nor revalidation ends it now: its possible handoff
    is named over that lookup, while the records stay torn and once they read again, and nothing is sent."""
    from ouroboros.project_admission import project_hold_fact
    from ouroboros.task_results import write_task_result
    from supervisor.queue_timeouts import pending_deadline_expirable

    task = accepted(host, tmp_path)
    task["metadata"] = {"schedule_occurrence": {"schedule_id": "schedule", "token": "original"}}
    write_task_result(host.root, "held", "scheduled", admitted_dispatch="none", schedule_admission={
        "token": "original", "schedule_id": "schedule", "status": "accepted", "dispatch": "possible",
        "task": copy.deepcopy(task)})
    path, original = restore_unreadable(host)
    [held] = host.pending
    assert held["_project_admission_restore_hold"]["reason"] == "project_routing_fence_lookup_failed"
    held["admitted_dispatch"] = "none"
    held["deadline_at"] = "2000-01-01T00:00:00Z"
    assert not pending_deadline_expirable(held), "its receipt, not its own marks, decides whether it may have run"
    sent = worker(host, monkeypatch)
    for torn in (True, False):
        if not torn:
            path.write_bytes(original)
        for _ in range(2):
            queue.enforce_task_timeouts()
            workers.assign_tasks()
            expiry.reap()
        assert not sent and host.pending == [held] and held.get("_terminalization_retry") is None
        assert held["_project_admission_restore_hold"]["reason"] == "project_dispatch_unconfirmed"
        assert project_hold_fact(held)["label"] == "Waiting: previous run unconfirmed"
    assert load_task_result(host.root, "held")["status"] == "scheduled"


@pytest.mark.parametrize('receipt', ['own', 'foreign', 'row_possible', 'paused'])
def test_a_held_schedule_past_its_deadline_is_named_only_by_its_deadlines_one_read_of_its_own_receipt(
        host, tmp_path, monkeypatch, receipt):  # noqa: F811
    """A held schedule-born row kept past its deadline is named by the one read that kept it
    (``pending_deadline_expirable``), never by a second reading of its receipt. Its own receipt (token, schedule and
    row) or its own queue mark keeps a possible handoff. Another token does not veto a deadline otherwise proved
    applicable to this unstarted row. Expiry is not a replay. An owner's hold keeps it before the receipt read."""
    from ouroboros.task_results import write_task_result
    from supervisor import schedule_occurrence
    from supervisor.task_admission import revalidate_project_holds

    task = accepted(host, tmp_path)
    task['metadata'] = {'schedule_occurrence': {'schedule_id': 'schedule', 'token': 'original'}}
    def receipt_of(token):
        return {'token': token, 'schedule_id': 'schedule', 'status': 'accepted', 'dispatch': 'possible',
                'task': copy.deepcopy(task)}

    write_task_result(host.root, 'held', 'scheduled', admitted_dispatch='none',
                      schedule_admission=receipt_of('original'))
    path, original = restore_unreadable(host)
    path.write_bytes(original)
    [held] = host.pending
    assert held['_project_admission_restore_hold']['reason'] == 'project_routing_fence_lookup_failed'
    if receipt in {'foreign', 'row_possible'}:  # another occurrence's receipt stands on the record now
        write_task_result(host.root, 'held', 'scheduled', admitted_dispatch='none',
                          schedule_admission=receipt_of('foreign'))
    if receipt == 'row_possible':
        held['metadata']['schedule_occurrence']['dispatch'] = 'possible'
    held['admitted_dispatch'] = 'none'
    held['deadline_at'] = '2000-01-01T00:00:00Z'
    if receipt == 'paused':
        held['_owner_hold'] = {'reason': 'owner_stop'}

    def second_reading(*_args, **_kwargs):
        raise AssertionError('the receipt was read again for the words')

    monkeypatch.setattr(schedule_occurrence, '_restore_reading', second_reading)
    with queue._queue_lock:
        revalidate_project_holds()
    expected = ('deadline' if receipt == 'foreign' else 'project_routing_fence_lookup_failed'
                if receipt == 'paused' else 'project_dispatch_unconfirmed')
    assert held['_project_admission_restore_hold']['reason'] == expected
    assert (held.get('_terminalization_retry') or {}).get('trigger') == ('deadline' if receipt == 'foreign' else None)
    assert host.pending == [held]
    assert load_task_result(host.root, 'held')['status'] == 'scheduled'


@pytest.mark.parametrize('basis', ['valid', 'absent', None, 'legacy', 'invalid'])
def test_a_damaged_carrier_is_named_unproven_while_the_project_records_stay_torn(
        host, tmp_path, monkeypatch, basis):  # noqa: F811
    """What memory alone proves is not waited on: a carrier damaged in the row is told apart from a read that is
    retried even while the Project records, read before it, stay unreadable, so it never says it checks again by
    itself. A sound carrier under the same outage keeps that temporary wait and starts after its Resume once the
    records read again; the damaged one keeps its hold and never starts."""
    from ouroboros.project_admission import project_hold_fact

    accepted(host, tmp_path)
    path, original = restore_unreadable(host)  # torn through the next passes
    row = host.pending[0]
    if basis == 'absent':
        row.pop('_project_admission')
    elif basis == 'legacy':
        row['_project_admission']['legacy_basis'] = True
    elif basis == 'invalid':
        row['_project_admission']['frozen'] = 'yes'
    elif basis is None:
        row['_project_admission'] = None
    sent = worker(host, monkeypatch)
    for _ in range(2):
        workers.assign_tasks()
    hold = copy.deepcopy(row['_project_admission_restore_hold'])
    if basis == 'valid':
        assert hold['reason'] == 'project_routing_fence_lookup_failed'
        assert project_hold_fact(row)['label'] == 'Waiting for Project verification'
    else:
        assert hold['reason'] == 'project_assignment_unproven'
        assert 'automatic recovery is not authorized' in hold['detail']
        assert project_hold_fact(row)['label'] == 'Held: original Project not recorded'
    path.write_bytes(original)
    workers.assign_tasks()
    assert not sent  # the saved work of an app stop waits for its Resume
    resume_after_app_stop(host, 'held')
    workers.assign_tasks()
    workers.assign_tasks()
    if basis == 'valid':
        assert [task['id'] for task in sent] == ['held']
    else:
        assert not sent and row['_project_admission_restore_hold'] == hold


@pytest.mark.parametrize('earlier', ['project_dispatch_unconfirmed', None])
def test_a_restore_that_cannot_read_cancel_intent_keeps_a_possible_earlier_run_named_first(
        host, tmp_path, monkeypatch, earlier):  # noqa: F811
    """A saved row with no admitted basis, restored while its cancel intent cannot be read, is admitted held as
    unproven; a possible earlier run it was already held for stays its named reason, never overwritten."""
    from ouroboros.project_admission import ASSIGNMENT_UNPROVEN
    from supervisor import ended_work_helpers

    row = accepted(host, tmp_path)
    row.pop('_project_admission', None)
    if earlier:
        row['_project_admission_restore_hold'] = {'reason': earlier, 'detail': 'It may already have run.'}
    assert queue.persist_queue_snapshot()
    host.pending.clear()

    def unreadable(*_a, **_kw):
        raise OSError('synthetic cancel-intent read failure')

    monkeypatch.setattr(ended_work_helpers, 'restore_custody_owns', unreadable)
    queue.restore_pending_from_snapshot()
    [restored] = host.pending
    assert restored['_cancel_intent_authority_hold'] and restored['project_id'] == 'target'
    assert restored['_project_admission_restore_hold']['reason'] == (earlier or ASSIGNMENT_UNPROVEN)
