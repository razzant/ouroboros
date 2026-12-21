"""Housekeeping stays live across a server generation. Age-only retirement runs in the child
on producer/deadline/startup facts, with task sources behind the recovery gate. Finished working
and review copies leave on two server passes of their own, never behind the custody pass; the
memory-journal observation stays once per generation."""
from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from ouroboros import server_maintenance as sm
from ouroboros.startup_migrations import prepare_startup_state
from ouroboros.task_results import write_task_result

_OLD = time.time() - 30 * 86400  # past the default 7-day GC retention


def _aged(path, text="x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    os.utime(path, (_OLD, _OLD))
    return path


@pytest.fixture
def root(tmp_path, monkeypatch):
    data = tmp_path / "data"
    prepare_startup_state(data)
    monkeypatch.setattr(sm, "DATA_DIR", data)
    monkeypatch.setattr(sm, "_STARTUP_RECOVERY_GAPS", [False])
    return data


def _reconcile_pass(monkeypatch):
    """One real reconcile pass, its unrelated steps idle."""
    monkeypatch.setattr(sm, "_periodic_zombie_reconcile", lambda **_kw: None)
    monkeypatch.setattr(sm, "_run_drive_custody_pass", lambda *_a: None)
    monkeypatch.setattr(sm, "_tick_maintenance_child", lambda: None)
    monkeypatch.setattr("supervisor.workspace_preparation.recover_interrupted_preparations", lambda *a, **k: None)
    monkeypatch.setattr("ouroboros.review_operation.retire_dead_review_pointers_softly", lambda *a, **k: None)
    monkeypatch.setattr("ouroboros.late_review_marks.replay_owed_late_reviews", lambda *a, **k: None)
    sm._run_periodic_reconcile_sweep([0.0], latch=SimpleNamespace(release=lambda: None))
    from ouroboros.maintenance import run_job
    run_job(sm.DATA_DIR, "runtime_retirement")


def _call_queue(root, running=()):
    from ouroboros.utils import atomic_write_json
    stamp = {'generation': 'call-test', 'ts': datetime.fromtimestamp(time.time(), timezone.utc).isoformat()}
    atomic_write_json(root / 'state/queue_snapshot.json', {**stamp, 'running': [{'id': task} for task in running]})
    atomic_write_json(root / 'state/queue.alive', stamp)


@pytest.mark.parametrize('days', [1, 7, 30])
def test_call_wire_ages_under_shared_retention_only_after_task_is_proven_over(root, monkeypatch, days):
    from ouroboros import maintenance, maintenance_jobs, maintenance_retirement, task_status

    monkeypatch.setenv('OUROBOROS_GC_RETENTION_DAYS', str(days))
    now = time.time()
    journals = {}
    for task_id, status, age in [('old', 'completed', days + 1), ('young', 'completed', days - .5),
                                 ('running', 'running', days + 1), ('held', 'completed', days + 1),
                                 ('unknown', None, days + 1)]:
        path = root / 'task_results/artifacts' / task_id / 'conversation-wire.jsonl'
        _aged(path, _wire_record('all original wire bytes'))
        os.utime(path, (now - age * 86400,) * 2)
        journals[task_id] = path
        if status:
            _call_result(root, task_id, status)
    adjacent = _aged(journals['old'].parent / 'caption.jsonl', 'canonical evidence')
    # Use the real queue-snapshot liveness predicate, including its unknown case.
    _call_queue(root, ['held'])
    assert task_status.task_has_live_queue_ownership(root, 'held')
    assert not task_status.task_has_live_queue_ownership(root, 'old')
    assert maintenance_jobs.job(root, 'runtime_retirement')['next_due'] <= now
    assert maintenance.run_job(root, 'runtime_retirement')['state'] == 'done'
    assert not journals['old'].exists()
    assert all(path.exists() for name, path in journals.items() if name != 'old')
    assert adjacent.read_text() == 'canonical evidence'
    assert maintenance_jobs.job(root, 'runtime_retirement')['call_wire_waiting'] == ['held']
    assert 'runtime_retirement' not in maintenance.due(root), 'a journal waiting by name owes the server no pass'
    # Once live ownership ends a child already running removes only the aged journal, with no terminal rewrite.
    _call_queue(root)
    assert maintenance.run_job(root, 'runtime_retirement')['state'] == 'done'
    assert not journals['held'].exists() and journals['running'].exists()
    assert 'call_wire_waiting' not in maintenance_jobs.job(root, 'runtime_retirement')
    deadline = journals['young'].stat().st_mtime + days * 86400
    assert maintenance_jobs.job(root, 'runtime_retirement')['next_due'] == pytest.approx(deadline, rel=0, abs=1e-6)
    with monkeypatch.context() as clock:
        clock.setattr(maintenance_retirement.time, 'time', lambda: deadline + 1)
        _call_queue(root)
        assert maintenance.run_job(root, 'runtime_retirement')['state'] == 'done'
        assert not journals['young'].exists()
    assert journals['running'].read_text() == journals['unknown'].read_text() == _wire_record('all original wire bytes')


def test_call_wire_sweep_keeps_unknown_ownership_and_symlinks(root, monkeypatch):
    from ouroboros import maintenance_retirement, task_status

    journal = _wire(root, 'done')
    _call_result(root, 'done')
    # An absent snapshot cannot prove that the terminal task has no live owner.
    (root / 'state/queue_snapshot.json').unlink(missing_ok=True)
    assert task_status.task_has_live_queue_ownership(root, 'done')
    maintenance_retirement.prune_call_wire_journals(root)
    assert journal.read_text() == _wire_record('whole wire')
    _call_queue(root)
    outside = _aged(root / 'elsewhere/conversation-wire.jsonl', 'outside')
    for task_id in ('linked-dir', 'linked-file'):
        _call_result(root, task_id)
    (journal.parent.parent / 'linked-dir').symlink_to(outside.parent, target_is_directory=True)
    linked_file = journal.parent.parent / 'linked-file/conversation-wire.jsonl'
    linked_file.parent.mkdir()
    linked_file.symlink_to(outside)
    # Even a terminal row cannot authorize deletion with a live lineage process.
    monkeypatch.setattr('ouroboros.body_candidate.live_lineage_processes', lambda *_, **_kw: [123])
    maintenance_retirement.prune_call_wire_journals(root)
    assert journal.exists()
    monkeypatch.setattr('ouroboros.body_candidate.live_lineage_processes', lambda *_, **_kw: [])
    maintenance_retirement.prune_call_wire_journals(root)
    assert not journal.exists()
    assert outside.read_text() == 'outside' and linked_file.is_symlink()


def _wire(root, task_id, text='whole wire'):
    """TASK_ID's aged call wire journal."""
    return _aged(root / 'task_results' / 'artifacts' / task_id / 'conversation-wire.jsonl', _wire_record(text))


def _wire_record(raw):
    from ouroboros.contracts.realtime import canonical_json

    return canonical_json({'at': _OLD, 'connection': 1, 'direction': 'host', 'raw': raw}) + '\n'


def _call_meta(task_id):
    return {'execution_transport': {'kind': 'live_conversation', 'call_id': 'call-' + task_id,
                                     'feature': 'live_conversation', 'model': 'test-voice', 'provider': 'test'}}


def _call_result(root, task_id, status='completed'):
    return write_task_result(root, task_id, status, metadata=_call_meta(task_id))


def _declare_wire_output(root, task_id, cwd, output):
    from ouroboros.tools.kept_service_outputs import declaration_path
    from ouroboros.utils import atomic_write_json

    path = declaration_path(root, task_id, 'launch-' + 'a' * 32)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, {'schema': 1, 'task_id': task_id, 'cwd': str(cwd), 'outputs': [output]})
    return path


@pytest.mark.parametrize('output', ['file', 'directory', 'alias', 'case-alias', 'case-sibling'])
def test_call_wire_checks_actual_declared_output_not_just_its_name(root, output):
    from ouroboros import maintenance, maintenance_jobs, maintenance_retirement as retirement

    job = retirement.JOB
    assert maintenance.run_job(root, job)['state'] == 'done'
    target, clear = _wire(root, 'owed'), _wire(root, 'clear')
    spelling = target
    if output == 'directory':
        spelling = target.parent
    elif output == 'alias':
        spelling = target.parent / 'alias'
        try:
            spelling.symlink_to(target)
        except OSError as exc:
            pytest.skip(f'Cannot create a symlink on this test volume: {exc}')
    elif output in ('case-alias', 'case-sibling'):
        spelling = target.with_name(target.name.upper())
        if spelling.exists() != (output == 'case-alias'):
            pytest.skip('Needs a matching case policy on the test volume')
        if output == 'case-sibling':
            spelling.write_text('a distinct result', encoding='utf-8')
    declaration = _declare_wire_output(root, 'owed', target.parent, os.path.relpath(spelling, target.parent))
    _call_queue(root)
    for task in ('owed', 'clear'):
        _call_result(root, task)
    assert maintenance.run_job(root, job)['state'] == 'done' and not clear.exists()
    row = maintenance_jobs.job(root, job)
    if output == 'case-sibling':
        assert not target.exists() and spelling.read_text() == 'a distinct result' and not row.get('call_wire_waiting')
    else:
        assert target.exists() and row['call_wire_waiting'] == ['owed']
        declaration.unlink()  # no capture of the source exists, so there is no remaining reason to hold it
        assert maintenance.run_job(root, job)['state'] == 'done' and not target.exists()


@pytest.mark.parametrize('named', [False, True], ids=['whole-pass', 'named-retry'])
@pytest.mark.parametrize(('backend_output', 'host_via_home'), [
    ('../conversation-wire.jsonl', False),
    ('/work/site/../conversation-wire.jsonl', True),
], ids=['relative-and-absolute-host', 'absolute-and-home-host'])
def test_docker_output_debt_holds_possible_mount_members_and_explicit_host_files(
        root, monkeypatch, named, backend_output, host_via_home):
    from ouroboros import maintenance_retirement as retirement
    from ouroboros.process_census import LAUNCH_SCOPE_PREFIX
    from ouroboros.tools.kept_service_outputs import declaration_path, declare_kept
    from ouroboros.tools.registry import ToolContext

    names = ('mapped', 'nested', 'host', 'clear')
    wires = {name: _wire(root, name, name) for name in names}
    originals = {name: path.read_bytes() for name, path in wires.items()}
    for name in names:
        _call_result(root, name)
    _call_queue(root)
    cwd = wires['mapped'].parent / 'site'
    cwd.mkdir()
    host_output = str(wires['host'])  # native drive-qualified absolute on Windows
    if host_via_home:
        monkeypatch.setenv('HOME', str(root))
        monkeypatch.setenv('USERPROFILE', str(root))
        host_output = '~/' + wires['host'].relative_to(root).as_posix()
    ctx = ToolContext(repo_dir=cwd, drive_root=root, task_id='docker-service', executor_ref={
        'type': 'docker_exec', 'container_name': 'fixture', 'path_mappings': [
            {'host_path': str(wires['mapped'].parent), 'backend_path': '/work'},
            {'host_path': str(wires['nested'].parent), 'backend_path': '/work/site/overlay'},
        ],
    })
    marker = LAUNCH_SCOPE_PREFIX + 'a' * 32
    monkeypatch.setattr('ouroboros.workspace_executor_paths._docker_output_probe',
                        lambda *_: pytest.fail('retirement must not probe Docker'))
    assert not declare_kept(ctx, {'cwd': str(cwd), 'outputs': [backend_output, host_output], 'before_outputs': {}},
                            launch=(root, ctx.task_id, 123, marker))
    declaration = declaration_path(root, ctx.task_id, 'launch-' + 'a' * 32)

    notes = {}
    if named:
        report = retirement._retry_wire(root, {retirement.WIRE_WAITING: list(names)}, notes, lambda: False)
    else:
        report = retirement.prune_call_wire_journals(root, notes=notes)
    assert report == {'removed': 1, 'kept': 3, 'skipped': 0, 'errors': 0}
    assert not wires['clear'].exists()
    assert {name for name, verdict in notes.items() if verdict is None} == {'mapped', 'nested', 'host'}
    for name in ('mapped', 'nested', 'host'):
        assert wires[name].read_bytes() == originals[name]

    declaration.unlink()  # no remaining capture debt or registered output
    pending = [name for name, verdict in notes.items() if verdict is None]
    report = retirement._retry_wire(root, {retirement.WIRE_WAITING: pending}, notes, lambda: False)
    assert report == {'removed': 3, 'kept': 0, 'skipped': 0, 'errors': 0}
    assert all(not path.exists() for path in wires.values())


@pytest.mark.parametrize('unknown', [False, True])
def test_call_wire_reads_debt_before_current_registration_and_never_sets_an_aged_due(root, monkeypatch, unknown):
    from ouroboros import maintenance, maintenance_jobs, maintenance_retirement as retirement
    from ouroboros.artifacts import _register_task_artifact_records, artifact_record
    from ouroboros.tools import kept_service_outputs as kept

    job = retirement.JOB
    assert maintenance.run_job(root, job)['state'] == 'done'
    target = _wire(root, 'owed')
    declaration = _declare_wire_output(root, 'owed', target.parent, target.name)
    if unknown:
        declaration.write_text('{', encoding='utf-8')
    _call_queue(root)
    _call_result(root, 'owed')
    assert maintenance.run_job(root, job)['state'] == 'done' and target.exists()
    assert 'owed' in maintenance_jobs.job(root, job)['call_wire_waiting'] and job not in maintenance.due(root)

    def inventory(base):
        # Capture registers the bytes in place, then removes the declaration before the inventory sees it.
        _register_task_artifact_records(target.parent, [artifact_record(target)])
        declaration.unlink()
        return []

    monkeypatch.setattr(kept, 'owed_declarations', inventory)
    assert maintenance.run_job(root, job)['state'] == 'done' and target.exists()
    assert 'call_wire_waiting' not in maintenance_jobs.job(root, job)


def test_call_wire_rechecks_debt_when_another_call_finishes_during_the_pass(root, monkeypatch):
    from ouroboros import maintenance, maintenance_jobs, maintenance_retirement as retirement
    from ouroboros.tools import kept_service_outputs as kept

    job = retirement.JOB
    assert maintenance.run_job(root, job)['state'] == 'done'
    first, late = _wire(root, 'first'), _wire(root, 'late')
    _call_result(root, 'first')
    _call_result(root, 'late', 'running')
    _call_queue(root, ['late'])
    # Exercise deterministic order on a named retry. The first read is truly empty.
    maintenance_jobs.record(root, job, call_wire_waiting=['first', 'late'], next_due=None)
    reads, inventory = [], kept.owed_declarations

    def finish_late(base):
        found = inventory(base)
        reads.append(len(found))
        if len(reads) == 1:
            _declare_wire_output(root, 'late', late.parent, late.name)
            _call_result(root, 'late')
            _call_queue(root)
        return found

    monkeypatch.setattr(kept, 'owed_declarations', finish_late)
    assert maintenance.run_job(root, job)['state'] == 'done'
    assert reads == [0, 1] and not first.exists() and late.exists()
    assert maintenance_jobs.job(root, job)['call_wire_waiting'] == ['late']


def _revision(root):
    from ouroboros import store

    with store.open_store(root, write=False) as txn:
        return txn.revision()


class _Killed(BaseException):
    """The child process ending mid-pass: no handler and no end write of the pass runs."""


def test_a_waiting_wire_is_judged_again_only_by_its_exact_name_and_never_through_a_link(root, monkeypatch):
    """#3793: the waiting set names task ids. A name that is no exact task id, a linked folder, a journal that is no
    regular file or a folder that is gone leaves the waiting set; nothing outside the artifact family is touched."""
    from ouroboros import maintenance, maintenance_jobs
    from ouroboros import maintenance_retirement as retirement

    assert maintenance.run_job(root, retirement.JOB)['state'] == 'done'
    artifacts = root / 'task_results' / 'artifacts'
    outside = _aged(root / 'elsewhere' / 'conversation-wire.jsonl', 'outside')
    for task_id in ('linked', 'folder'):
        _call_result(root, task_id)
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / 'linked').symlink_to(outside.parent, target_is_directory=True)
    (artifacts / 'folder' / 'conversation-wire.jsonl').mkdir(parents=True)
    names = ['../elsewhere', ' linked', 'linked', 'folder', 'missing', 'folder/../linked', '', 'a' * 129, 7]
    maintenance_jobs.record(root, retirement.JOB, call_wire_waiting=names)
    _call_queue(root)
    reports, retry = [], retirement._retry_wire

    def observed(*args):
        report = retry(*args)
        reports.append(report)
        return report

    monkeypatch.setattr(retirement, '_retry_wire', observed)
    assert maintenance.run_job(root, retirement.JOB)['state'] == 'done'
    assert reports == [{'removed': 0, 'kept': 0, 'skipped': 8, 'errors': 0}]
    assert outside.read_text() == 'outside' and (artifacts / 'folder' / 'conversation-wire.jsonl').is_dir()
    assert 'call_wire_waiting' not in maintenance_jobs.job(root, retirement.JOB)
    maintenance.run_job(root, retirement.JOB)
    assert len(reports) == 1, 'no second named pass once the waiting set clears'


def test_a_waiting_wire_goes_only_on_fresh_ownership_identity_age_and_keep(root, monkeypatch):
    """#3793: each retry reads ownership, the file's identity and age and the owner's Keep again, under the task's
    custody lock. A live owner or a held lock keeps the name waiting; a file replaced while ownership was read is never
    that candidate (a young one owes its own age, an older one waits again); Keep keeps the journal and drops the name,
    its release waking the step; an unchanged wait writes nothing."""
    from ouroboros import maintenance, maintenance_jobs, maintenance_retirement, owner_keep, subagent_worktrees
    from ouroboros.task_custody import task_custody_lock

    job = maintenance_retirement.JOB
    assert maintenance.run_job(root, job)['state'] == 'done'
    days = maintenance_retirement.get_gc_retention_days()
    journals = {}
    for task_id in ('busy', 'kept', 'live', 'older', 'young'):
        _call_result(root, task_id)
        journals[task_id] = _wire(root, task_id)
    before = maintenance_jobs.job(root, job).get('next_due')
    maintenance_jobs.record(root, job, call_wire_waiting=sorted(journals))
    assert owner_keep.set_owner_keep(root, 'kept', keep=True, source={'basis': 'test'})['keep'] is True
    _call_queue(root, ['live'])
    proven, replaced = subagent_worktrees._task_proven_over, []

    def replaced_while_read(task_id, data_dir, live, **kwargs):
        answer = proven(task_id, data_dir, live, **kwargs)
        if task_id in ('older', 'young') and task_id not in replaced:  # the task wrote its wire again meanwhile
            fresh = journals[task_id].with_name('replacement')
            fresh.write_text(_wire_record('a new wire'), encoding='utf-8')
            stamp = time.time() if task_id == 'young' else _OLD - 86400
            os.utime(fresh, (stamp, stamp))
            os.replace(fresh, journals[task_id])
            replaced.append(task_id)
        return answer

    monkeypatch.setattr(subagent_worktrees, '_task_proven_over', replaced_while_read)
    with monkeypatch.context() as narrow:
        narrow.setattr(maintenance_retirement, 'prune_call_wire_journals',
                        lambda *_a, **_kw: pytest.fail('named retry must not discover the family'))
        with task_custody_lock(root, 'busy', timeout_sec=0) as locked:
            assert locked
            assert maintenance.run_job(root, job)['state'] == 'done'
            assert all(path.exists() for path in journals.values())
            row = maintenance_jobs.job(root, job)
            assert row['call_wire_waiting'] == ['busy', 'live', 'older']
            own_age = journals['young'].stat().st_mtime + days * 86400
            next_due = min(due for due in (before, own_age) if due is not None)
            assert row['next_due'] == pytest.approx(next_due, rel=0, abs=1e-6)
            assert maintenance.run_job(root, job)['state'] == 'done'
            assert not journals['older'].exists(), 'the older file, unchanged now'
            assert maintenance_jobs.job(root, job)['call_wire_waiting'] == ['busy', 'live']
            revision = _revision(root)
            assert maintenance.run_job(root, job)['state'] == 'done'
            assert _revision(root) == revision, 'an unchanged wait writes nothing'
        assert maintenance.run_job(root, job)['state'] == 'done' and not journals['busy'].exists()
        assert maintenance_jobs.job(root, job)['call_wire_waiting'] == ['live']
        _call_queue(root)
        assert maintenance.run_job(root, job)['state'] == 'done' and not journals['live'].exists()
    assert 'call_wire_waiting' not in maintenance_jobs.job(root, 'runtime_retirement')
    assert journals['kept'].read_text() == _wire_record('whole wire') and journals['young'].read_text() == _wire_record('a new wire')
    owner_keep.set_owner_keep(root, 'kept', keep=False, source={'basis': 'test'})
    assert maintenance_retirement.due(root, maintenance_jobs.job(root, 'runtime_retirement'), {}, False)
    assert maintenance.run_job(root, 'runtime_retirement')['state'] == 'done'
    assert not journals['kept'].exists() and journals['young'].exists()


def test_a_reached_deadline_is_taken_by_the_pass_that_answers_it_and_never_comes_back(root, monkeypatch):
    """#3793: an owed pass takes the reached ``next_due`` it answers before its steps run. A producer scheduling during
    the pass changes ``arrival`` with its own deadline, never bringing that past one back; one at the very same instant
    (a coarse clock) stays owed; a pass stopped, or ended without its last write, stays owed."""
    from ouroboros import delegate_state_sweep, maintenance, maintenance_jobs
    from ouroboros import maintenance_retirement as retirement

    def row():
        return maintenance_jobs.job(root, 'runtime_retirement')

    days, stop, step = retirement.get_gc_retention_days(), [], [lambda root: {}]
    monkeypatch.setattr(delegate_state_sweep, 'sweep_settled_delegate_state', lambda root: step[0](root))
    retirement.artifact_changed(root, immediate=True)
    assert maintenance.run_job(root, 'runtime_retirement')['state'] == 'done'  # the root's first pass
    retirement.artifact_changed(root, timestamp=time.time() - 2 * days * 86400)  # already of age: reached
    stamp = time.time() + 3600 - days * 86400
    step[0] = lambda root: retirement.artifact_changed(root, timestamp=stamp) or {}  # a producer during the pass
    assert maintenance.run_job(root, 'runtime_retirement')['state'] == 'done'
    assert row()['next_due'] == stamp + days * 86400 and not retirement.due(root, row(), {}, False)
    with monkeypatch.context() as clock:
        instant = time.time() + 7200
        clock.setattr(retirement.time, 'time', lambda: instant)
        retirement.artifact_changed(root, immediate=True)
        step[0] = lambda root: retirement.artifact_changed(root, immediate=True) or {}  # the same instant
        assert maintenance.run_job(root, 'runtime_retirement')['state'] == 'done'
        assert row()['next_due'] == instant and retirement.due(root, row(), {}, False), 'an arrival never lost'
        step[0] = lambda root: {}
        assert maintenance.run_job(root, 'runtime_retirement')['state'] == 'done'
        assert not retirement.due(root, row(), {}, False), 'answered once: at rest'
    retirement.artifact_changed(root, immediate=True)
    step[0] = lambda root: stop.append(True) or {}
    assert maintenance.run_job(root, 'runtime_retirement', should_stop=lambda: bool(stop))['state'] == 'pending'
    assert row()['state'] == 'pending' and retirement.due(root, row(), {}, False), 'a stopped pass stays owed'
    step[0] = lambda root: {}
    assert maintenance.run_job(root, 'runtime_retirement')['state'] == 'done'
    retirement.artifact_changed(root, immediate=True)

    def killed(root):
        raise _Killed()

    step[0] = killed
    with pytest.raises(_Killed):
        maintenance.run_job(root, 'runtime_retirement')
    assert row()['state'] == 'pending' and row().get('next_due') is None, 'the reached deadline was taken first'
    assert retirement.due(root, row(), {}, False), 'a pass that ended without its last write stays owed'
    step[0] = lambda root: {}
    assert maintenance.run_job(root, 'runtime_retirement')['state'] == 'done'
    assert not retirement.due(root, row(), {}, False)


@pytest.mark.parametrize('failure', ['contention', 'io'])
def test_failed_retirement_keeps_an_independent_future_deadline_without_spinning(root, monkeypatch, failure):
    from ouroboros import delegate_state_sweep, maintenance, maintenance_jobs, store
    from ouroboros import maintenance_retirement as retirement

    now = float(int(time.time()))
    future = now + 3600
    monkeypatch.setattr(retirement.time, 'time', lambda: now)
    with store.open_store(root, write=True) as txn:
        retirement.schedule_in(txn, future)
    retirement.record_startup(root, gaps=True)  # changed inputs, not the future timer, owe the whole pass

    def fail(_root):
        if failure == 'contention':
            raise store.StoreBusy('test refusal', reason='contention')
        raise OSError('test inspection failure')

    with monkeypatch.context() as broken:
        broken.setattr(delegate_state_sweep, 'sweep_settled_delegate_state', fail)
        result = maintenance.run(root, lane='ordinary')['jobs'][retirement.JOB]
        assert result['state'] == ('pending' if failure == 'contention' else 'failed')
    row = maintenance_jobs.job(root, retirement.JOB)
    assert row.get('errors', []) == (['delegate_state'] if failure == 'io' else []) and row['next_due'] == future
    if failure == 'contention':
        assert retirement.JOB in maintenance.due(root)
        assert maintenance.run_job(root, retirement.JOB)['state'] == 'done'
        assert maintenance_jobs.job(root, retirement.JOB)['next_due'] == future
    else:
        assert retirement.JOB not in maintenance.due(root)
        assert maintenance.run_job(root, retirement.JOB) is None
    monkeypatch.setattr(retirement.time, 'time', lambda: future)
    assert maintenance.run_job(root, retirement.JOB)['state'] == 'done'
    assert maintenance.run_job(root, retirement.JOB) is None


def test_retirement_claim_uses_arrival_before_scan_and_leaves_busy_work_owed(root, monkeypatch):
    from ouroboros import delegate_state_sweep, maintenance, maintenance_jobs, store
    from ouroboros import maintenance_retirement as retirement

    assert maintenance.run_job(root, retirement.JOB)['state'] == 'done'
    retirement.record_startup(root, gaps=True)  # owe full discovery before any timer exists
    _call_queue(root)
    journal = _wire(root, 'ready')
    claim = retirement._consume_reached

    def publish_just_before_claim(base):
        _call_result(base, 'ready')  # the physical candidate exists when the pass claims the reached age
        return claim(base)

    with monkeypatch.context() as producer:
        producer.setattr(retirement, '_consume_reached', publish_just_before_claim)
        assert maintenance.run_job(root, retirement.JOB)['state'] == 'done'
    row = maintenance_jobs.job(root, retirement.JOB)
    assert not journal.exists() and row['next_due'] is None and not retirement.due(root, row, {}, False)

    def refused(_root):
        raise store.StoreBusy('held', reason='contention')

    with monkeypatch.context() as blocked:
        blocked.setattr(delegate_state_sweep, 'sweep_settled_delegate_state', refused)
        retirement.artifact_changed(root, immediate=True)
        assert maintenance.run(root)['jobs'][retirement.JOB]['state'] == 'pending'
        row = maintenance_jobs.job(root, retirement.JOB)
        assert row['state'] == 'pending' and row['next_due'] is None and not row['errors']
        assert retirement.due(root, row, {}, False)
    assert maintenance.run_job(root, retirement.JOB)['state'] == 'done'


@pytest.mark.parametrize('narrow', [False, True])
def test_wire_replaced_at_custody_entry_survives_both_paths(root, monkeypatch, narrow):
    from ouroboros import maintenance, maintenance_jobs, owner_keep
    from ouroboros import maintenance_retirement as retirement
    from ouroboros.task_custody import holds_task_custody_lock

    if narrow:
        assert maintenance.run_job(root, retirement.JOB)['state'] == 'done'
    paths = {tid: _wire(root, tid) for tid in ('old', 'owned', 'young')}
    for tid in paths:
        _call_result(root, tid)
    if narrow:  # simulate a completed discovery with these exact names still owed
        maintenance_jobs.record(root, retirement.JOB, next_due=None, call_wire_waiting=sorted(paths))
    _call_queue(root)
    now = float(int(time.time()))
    days = retirement.get_gc_retention_days()
    gate = owner_keep.gate

    @contextmanager
    def replacing(base, tid, **kw):
        with gate(base, tid, **kw) as why:
            if tid not in paths:
                yield why
                return
            assert not why and holds_task_custody_lock(base, tid)
            if tid == 'owned':
                _call_queue(root, ['owned'])  # the earlier negative proof no longer stands
                yield why
                return
            path = paths[tid]
            fresh = path.with_name('replacement')
            fresh.write_text(_wire_record('new wire'), encoding='utf-8')
            stamp = now if tid == 'young' else _OLD
            os.utime(fresh, (stamp, stamp))
            os.replace(fresh, path)
            yield why

    with monkeypatch.context() as entering:
        entering.setattr(owner_keep, 'gate', replacing)
        assert maintenance.run_job(root, retirement.JOB)['state'] == 'done'
    assert paths['old'].read_text() == paths['young'].read_text() == _wire_record('new wire')
    assert paths['owned'].read_text() == _wire_record('whole wire')
    row = maintenance_jobs.job(root, retirement.JOB)
    assert row['call_wire_waiting'] == ['old', 'owned']
    assert row['next_due'] == now + days * 86400
    _call_queue(root)
    assert maintenance.run_job(root, retirement.JOB)['state'] == 'done'
    assert not paths['old'].exists() and not paths['owned'].exists() and paths['young'].exists()


@pytest.mark.parametrize('failed_probe', ['directory', 'file', 'header_read', 'store', 'gate_store', 'gate_read_raced'])
def test_unreadable_named_wire_remains_owed_on_first_full_and_narrow_passes(root, monkeypatch, failed_probe):
    from ouroboros import maintenance, maintenance_jobs, storage_removers, store, task_results
    from ouroboros import maintenance_retirement as retirement

    journal = _wire(root, 'held')
    _call_result(root, 'held')
    _call_queue(root)
    real_lstat, real_read = os.lstat, task_results.load_task_result
    hard = failed_probe in ('directory', 'file', 'header_read')

    def storage_failed():
        return any(phrase.startswith(retirement.JOB + ':') for phrase in storage_removers.not_ok(
            storage_removers.place_removers(root, engine=False)))

    def lstat(path, *args, **kwargs):
        if path == str(journal.parent) or path == journal.parent:
            raise PermissionError('test directory refusal')
        return real_lstat(path, *args, **kwargs)

    def read(base, tid, **kw):
        from ouroboros.task_custody import holds_task_custody_lock

        if tid == 'held':
            locked = holds_task_custody_lock(base, tid)
            if (failed_probe == 'store' and kw.get('signed') and not locked
                    or failed_probe == 'gate_store' and kw.get('signed') and locked
                    or failed_probe == 'gate_read_raced' and not kw.get('signed') and locked):
                if locked:
                    assert store.bounded_wait(1) == 0
                raise store.StoreBusy('test store refusal', reason='contention')
        return real_read(base, tid, **kw)

    with monkeypatch.context() as broken:
        if failed_probe == 'directory':
            broken.setattr(os, 'lstat', lstat)
        elif failed_probe == 'file':
            real_path_lstat = type(journal).lstat

            def inaccessible(path):
                if path == journal:
                    raise PermissionError('test wire refusal')
                return real_path_lstat(path)

            broken.setattr(type(journal), 'lstat', inaccessible)
        elif failed_probe == 'header_read':
            from ouroboros.confined_files import ConfinedDirectory

            open_for_read = ConfinedDirectory.open_for_read

            def inaccessible(directory, name):
                if name == journal.name:
                    raise PermissionError('test wire read refusal after a successful stat')
                return open_for_read(directory, name)

            broken.setattr(ConfinedDirectory, 'open_for_read', inaccessible)
        else:
            broken.setattr(task_results, 'load_task_result', read)
        for whole in (True, False, True):
            if whole:
                retirement.artifact_changed(root, immediate=True)
            assert maintenance.run_job(root, retirement.JOB)['state'] == ('failed' if hard else 'done')
            assert maintenance_jobs.job(root, retirement.JOB)['call_wire_waiting'] == ['held']
            assert retirement.JOB not in maintenance.due(root)
            assert storage_failed() is hard
        events = root / 'logs/events.jsonl'
        rows = map(json.loads, events.read_text().splitlines()) if events.exists() else ()
        failures = [event['reports']['call_wire'] for event in rows
                    if event.get('type') == 'runtime_retirement' and event.get('errors')]
        assert len(failures) == int(hard) and all(item['error_example'].startswith('held: ') for item in failures)
    assert journal.read_text() == _wire_record('whole wire')
    assert maintenance.run_job(root, retirement.JOB)['state'] == 'done'
    assert not journal.exists() and 'call_wire_waiting' not in maintenance_jobs.job(root, retirement.JOB)
    assert not storage_failed()


@pytest.mark.parametrize('failure', ['terminal', 'rewrapped', 'gate', 'sqlite_only', 'unrelated'])
def test_wire_reports_the_name_lock_before_nested_readers_hide_it(tmp_path, monkeypatch, failure):
    from ouroboros import maintenance, maintenance_jobs, maintenance_retirement as retirement, store, store_import
    from ouroboros import task_results, task_store
    from ouroboros.task_custody import holds_task_custody_lock

    monkeypatch.setattr(store_import, '_lock_tier', lambda *_a: {'tier': store.TIER_NAME, 'basis': 'test'})
    prepare_startup_state(tmp_path)
    assert store.probe(tmp_path) == ('present', store.TIER_NAME)
    job, task = retirement.JOB, 'held'
    assert maintenance.run_job(tmp_path, job)['state'] == 'done'
    journal = _wire(tmp_path, task)
    _call_result(tmp_path, task)
    _call_queue(tmp_path, [task] if failure == 'unrelated' else [])
    maintenance_jobs.record(tmp_path, job, next_due=None, call_wire_waiting=[task])
    exists, read, refusals = task_store.exists, task_results.load_task_result, []

    def refused(root, call):
        assert store.bounded_wait(1) == 0
        if failure == 'sqlite_only':
            refusals.append('sqlite')
            raise store.StoreBusy('SQLite busy', reason='contention')
        with store.name_lock(root, store.LOCK_NAME, timeout_sec=0):
            try:
                return call()
            except store.StoreBusy as exc:
                refusals.append(exc.lock_name)
                if failure == 'rewrapped':
                    raise RuntimeError('reader unavailable') from None
                raise

    def terminal_probe(root, tid):
        return refused(root, lambda: exists(root, tid)) if tid == task else exists(root, tid)

    def gate_probe(root, tid, **kwargs):
        if tid == task and not kwargs.get('signed') and holds_task_custody_lock(root, tid):
            return refused(root, lambda: read(root, tid, **kwargs))
        return read(root, tid, **kwargs)

    def optional_report_read(root, _name, _exc):
        with store.acquisition_budget(0):
            try:
                refused(root, lambda: exists(root, task))
            except store.StoreBusy:
                pass

    with monkeypatch.context() as blocked:
        blocked.setattr(maintenance, 'lane_jobs', lambda *_a: (job,))
        if failure == 'gate':
            blocked.setattr(task_results, 'load_task_result', gate_probe)
        elif failure == 'unrelated':
            blocked.setattr(maintenance, '_last_error', optional_report_read)
        else:
            blocked.setattr(task_store, 'exists', terminal_probe)
        result = maintenance._report_fields(json.dumps(maintenance.run(tmp_path, lane='ordinary')).encode())
    lock = {} if failure in ('sqlite_only', 'unrelated') else {'lock': store.LOCK_NAME, 'reason': 'contention'}
    assert refusals == ['sqlite' if failure == 'sqlite_only' else store.LOCK_NAME]
    assert result['jobs'][job] == {'state': 'done', 'items': 1, **lock}
    assert journal.exists() and maintenance_jobs.job(tmp_path, job)['call_wire_waiting'] == [task]
    _call_queue(tmp_path)
    with monkeypatch.context() as clean:
        clean.setattr(maintenance, 'lane_jobs', lambda *_a: (job,))
        result = maintenance._report_fields(json.dumps(maintenance.run(tmp_path, lane='ordinary')).encode())
    assert result['jobs'][job] == {'state': 'done', 'items': 1} and not journal.exists()


@pytest.mark.parametrize('narrow', [False, True])
def test_call_wire_keeps_registered_and_ambiguous_bytes_and_rechecks_the_call(root, tmp_path, monkeypatch, narrow):
    from ouroboros import maintenance, maintenance_jobs, maintenance_retirement as retirement, owner_keep
    from ouroboros.artifacts import copy_file_to_task_artifacts, registered_task_artifact
    from ouroboros.live_conversation import ConversationHost, WireJournal

    assert maintenance.run_job(root, retirement.JOB)['state'] == 'done'
    captured_paths, different_wire = {}, None
    for tid, name in [('ordinary', retirement.WIRE_JOURNAL), ('call-output', retirement.WIRE_JOURNAL),
                      *((tid, 'Conversation-Wire.jsonl') for tid in ('cased-output', 'alias-output', 'distinct-output'))]:
        source = _aged(tmp_path / tid / name, _wire_record('registered output'))
        ctx = SimpleNamespace(drive_root=root, task_id=tid)
        capture = copy_file_to_task_artifacts(ctx, source, kind='process_output')
        assert capture['name'] == name
        path = root / 'task_results/artifacts' / tid / retirement.WIRE_JOURNAL
        registered = path.with_name(name)
        if tid == 'cased-output':  # the registered spelling no longer resolves on a case-sensitive disk
            registered.rename(path.with_name('rename-hop'))
            path.with_name('rename-hop').rename(path)
            registered = path
        elif not path.exists():  # an insensitive disk already resolves this alias
            if tid == 'alias-output':
                path.hardlink_to(registered)
            else:
                different_wire = _wire(root, tid, 'a separate journal beside a registered output')
        os.utime(registered, (_OLD, _OLD))
        captured_paths[tid] = (name, registered)
        if tid == 'ordinary':
            write_task_result(root, tid, 'completed')
            assert not maintenance.due(root, lane='ordinary').count(retirement.JOB)
        else:
            _call_result(root, tid)

    plain = _wire(root, 'plain')  # matching shape but no persisted call authority
    write_task_result(root, 'plain', 'completed', metadata={'execution_transport': {'kind': 'live_conversation'}})
    short = _wire_record('first').encode('utf-8')
    second = _wire_record('second').encode('utf-8')
    long_first = _wire_record('a' * (1024 * 1024)).encode('utf-8')
    variants = {
        'two-rows': (short + second, True),
        'crlf': ((short + second).replace(b'\n', b'\r\n'), True),
        'foreign': (b'{unrelated}\n' + second, False),
        'case-mismatch': (short.replace(b'"raw"', b'"Raw"') + second, False),
        'malformed-long': (long_first.removesuffix(b'"}\n') + b'\n' + second, False),
        'invalid-utf8': (long_first.removesuffix(b'"}\n') + b'\xff"}\n', False),
    }
    for tid, (contents, _) in variants.items():
        path = _wire(root, tid)
        path.write_bytes(contents)
        os.utime(path, (_OLD, _OLD))
        _call_result(root, tid)
    replaced = _wire(root, 'replaced')
    _call_result(root, 'replaced')
    kept_manifest = _wire(root, 'corrupt-manifest')
    (kept_manifest.parent / '.artifact_manifest.json').write_text('{bad json', encoding='utf-8')
    _call_result(root, 'corrupt-manifest')
    positive = root / 'task_results/artifacts/positive' / retirement.WIRE_JOURNAL
    positive.parent.mkdir(parents=True)
    # Same observe/writer as the two admitted call doors use, without starting a call or a writer thread.
    writer = WireJournal(positive)
    writer.close()
    host = SimpleNamespace(wire=writer, connection_number=1, _connection_accounting=False)
    ConversationHost.observe(host, 'send', json.dumps({'instructions': 'a' * (1024 * 1024)}))
    os.utime(positive, (_OLD, _OLD))
    _call_result(root, 'positive')
    _call_queue(root)
    if narrow:
        names = [*captured_paths, *variants, 'plain', 'replaced', 'corrupt-manifest', 'positive']
        maintenance_jobs.record(root, retirement.JOB, next_due=None, call_wire_waiting=names)
        monkeypatch.setattr('ouroboros.review_thread_retention.retire_finished_review_threads',
                            lambda *_a, **_kw: pytest.fail('wire-only pass should not read reviews'))
    gate = owner_keep.gate

    @contextmanager
    def swap_authority(base, tid, **kw):
        with gate(base, tid, **kw) as why:
            if tid == 'replaced':
                write_task_result(base, tid, 'completed', metadata={})
            yield why

    monkeypatch.setattr(owner_keep, 'gate', swap_authority)
    assert maintenance.run_job(root, retirement.JOB)['state'] == 'failed'  # unreadable manifest, not an age decision
    assert not positive.exists()
    assert all(path.exists() for path in (plain, replaced, kept_manifest))
    for tid, (contents, retired) in variants.items():
        path = positive.parent.parent / tid / retirement.WIRE_JOURNAL
        assert path.exists() == (not retired), tid
        if not retired:
            assert path.read_bytes() == contents
    for tid, (name, path) in captured_paths.items():
        capture = registered_task_artifact(root, tid, name)
        assert capture['kind'] == 'process_output'
        assert path.read_text() == _wire_record('registered output')
    alias = captured_paths['alias-output'][1].with_name(retirement.WIRE_JOURNAL)
    assert alias.exists() and alias.samefile(captured_paths['alias-output'][1])
    if different_wire is not None:
        assert not different_wire.exists(), 'a distinct case-sensitive sibling does not register the journal'


def test_call_wire_inspects_only_a_bounded_first_record(root, monkeypatch):
    from ouroboros import maintenance, maintenance_retirement as retirement
    from ouroboros.confined_files import ConfinedDirectory

    limit = 512  # exercise the byte boundary with small synthetic files
    monkeypatch.setattr(retirement, '_WIRE_FIRST_RECORD_BYTES', limit)
    overhead = len(_wire_record('').encode('utf-8'))
    exact = _wire_record('x' * (limit - overhead - 1)).encode('utf-8').replace(b'\n', b'\r\n')
    too_long = exact.replace(b'"raw":"', b'"raw":"x', 1)  # LF moves one byte past the budget
    short = _wire_record('short').encode('utf-8')
    second = _wire_record('x' * (limit * 2)).encode('utf-8')
    variants = {'exact': (exact, True), 'too-long': (too_long, False),
                'short-complete': (short + second, True), 'long-complete': (exact + second, True),
                'short-incomplete': (short + second[:-1], False), 'long-incomplete': (exact + second[:-1], False)}
    journals = {}
    for tid, (contents, _) in variants.items():
        path = journals[tid] = _wire(root, tid)
        path.write_bytes(contents)
        os.utime(path, (_OLD, _OLD))
        _call_result(root, tid)
    _call_queue(root)

    open_for_read, reads = ConfinedDirectory.open_for_read, []

    @contextmanager
    def observed(handle, size):
        with handle:
            def read(count):
                start = handle.tell()
                assert (count == 1 and start == size - 1) or (0 < count <= limit - start)
                reads.append((size, start, count))
                return handle.read(count)

            yield SimpleNamespace(fileno=handle.fileno, seek=handle.seek, read=read)

    def watch(directory, name):
        handle, info = open_for_read(directory, name)
        return (observed(handle, info.st_size) if name == retirement.WIRE_JOURNAL else handle), info

    monkeypatch.setattr(ConfinedDirectory, 'open_for_read', watch)
    assert maintenance.run_job(root, retirement.JOB)['state'] == 'done'
    assert any(size == limit + 1 and count > 1 for size, _, count in reads)
    for tid, (contents, retired) in variants.items():
        assert journals[tid].exists() == (not retired), tid
        if not retired:
            assert journals[tid].read_bytes() == contents


def test_set_aside_wire_is_quiet_until_an_admissible_import(root):
    from ouroboros import maintenance, maintenance_jobs, maintenance_retirement as retirement, store_import
    from ouroboros.task_result_schema import TASK_RESULT_SCHEMA_VERSION
    from ouroboros.utils import atomic_write_json

    def reconcile():
        maintenance_jobs.record(root, 'legacy_reconcile', state='pending', cursor=None, done=0, total=None)
        store_import.run_legacy_reconcile(root, progress=None, should_stop=lambda: False)

    journals = {name: _wire(root, name) for name in ('aged', 'young')}
    now = time.time()
    os.utime(journals['young'], (now, now))
    for name in journals:
        atomic_write_json(root / 'task_results' / f'{name}.json', {'task_id': name, 'status': 'completed'})
    reconcile()  # invalid unstamped input occupies both ids without admitting a row
    assert all(store_import.occupied_reason(root, name) for name in journals)
    _call_queue(root)
    assert maintenance.run_job(root, retirement.JOB)['state'] == 'done'
    row = maintenance_jobs.job(root, retirement.JOB)
    assert not row.get('next_due') and not row.get('call_wire_waiting') and not row['errors']
    assert all(path.exists() for path in journals.values())
    for name in journals:
        atomic_write_json(root / 'task_results' / f'{name}.json', {'task_id': name, 'status': 'completed',
                          '_schema_version': TASK_RESULT_SCHEMA_VERSION, 'metadata': _call_meta(name)})
    reconcile()
    assert maintenance_jobs.job(root, retirement.JOB)['next_due'] < now
    assert maintenance.run_job(root, retirement.JOB)['state'] == 'done'
    assert not journals['aged'].exists() and journals['young'].exists()
    assert maintenance_jobs.job(root, retirement.JOB)['next_due'] == pytest.approx(
        journals['young'].stat().st_mtime + retirement.get_gc_retention_days() * 86400, abs=1e-6)


def test_a_wire_journal_at_its_exact_age_is_judged_once_on_a_clock_that_has_not_ticked(root, monkeypatch):
    """#3793: from the instant a journal reaches the GC age it is aged: removed once its task is proven over, waiting by
    name while not. Neither reports that instant again, so a frozen clock owes no second sweep and loses no journal."""
    from ouroboros import maintenance, maintenance_jobs
    from ouroboros import maintenance_retirement as retirement

    days = retirement.get_gc_retention_days()
    soon = float(int(time.time()) - days * 86400 + 3600)  # exact on a coarse filesystem too
    journals = {}
    for task_id in ('over', 'owned'):
        journals[task_id] = _wire(root, task_id)
        os.utime(journals[task_id], (soon, soon))
        _call_result(root, task_id)  # its terminal write schedules that age
    instant = journals['over'].stat().st_mtime + days * 86400
    assert journals['owned'].stat().st_mtime + days * 86400 == instant
    with monkeypatch.context() as clock:
        clock.setattr(retirement.time, 'time', lambda: instant)
        _call_queue(root, ['owned'])
        assert maintenance_jobs.job(root, 'runtime_retirement')['next_due'] == instant
        assert maintenance.run_job(root, 'runtime_retirement')['state'] == 'done'
        row = maintenance_jobs.job(root, 'runtime_retirement')
        assert not journals['over'].exists() and journals['owned'].exists()
        assert row['call_wire_waiting'] == ['owned'] and not retirement.due(root, row, {}, False)
        _call_queue(root)
        assert maintenance.run_job(root, 'runtime_retirement')['state'] == 'done' and not journals['owned'].exists()
        row = maintenance_jobs.job(root, 'runtime_retirement')
        assert 'call_wire_waiting' not in row and not retirement.due(root, row, {}, False)


def test_scoped_success_cannot_clear_discovery_or_unrelated_step_errors(root, monkeypatch):
    from ouroboros import delegate_state_sweep, maintenance, maintenance_jobs, storage_removers
    from ouroboros import maintenance_retirement as retirement

    journal = _wire(root, 'held')
    _call_result(root, 'held')
    _call_queue(root, ['held'])
    assert maintenance.run_job(root, retirement.JOB)['state'] == 'done'
    real = os.scandir

    def denied(path):
        if path == journal.parent.parent:
            raise PermissionError('family denied')
        return real(path)

    def unrelated(_root):
        return {'errors': 1}

    with monkeypatch.context() as broken:
        broken.setattr(os, 'scandir', denied)
        broken.setattr(delegate_state_sweep, 'sweep_settled_delegate_state', unrelated)
        retirement.artifact_changed(root, immediate=True)
        assert maintenance.run_job(root, retirement.JOB)['state'] == 'failed'
        _call_queue(root)
        assert maintenance.run_job(root, retirement.JOB)['state'] == 'failed'
        row = maintenance_jobs.job(root, retirement.JOB)
        assert not journal.exists() and not row.get('call_wire_waiting')
        assert row['errors'] == ['call_wire', 'delegate_state']
        assert f'{retirement.JOB}: failed' in storage_removers.not_ok(storage_removers.place_removers(root, engine=False))
        assert not retirement.due(root, row, {}, False)
    retirement.artifact_changed(root, immediate=True)
    assert maintenance.run_job(root, retirement.JOB)['state'] == 'done'


def test_first_terminal_write_wakes_retirement_even_if_the_named_retry_read_running(root, monkeypatch):
    from ouroboros import maintenance, maintenance_jobs, task_results
    from ouroboros import maintenance_retirement as retirement

    assert maintenance.run_job(root, retirement.JOB)['state'] == 'done'
    journal = _wire(root, 'racing')
    _call_result(root, 'racing', 'running')
    _call_queue(root)
    # A full pass could not read this running task and kept the name for an addressed retry.
    maintenance_jobs.record(root, retirement.JOB, next_due=None, call_wire_waiting=['racing'])
    assert retirement.JOB not in maintenance.due(root)
    read = task_results.load_task_result

    def settle_after_read(base, tid, **flags):
        observed = read(base, tid, **flags)
        if tid == 'racing':
            assert observed[0]['status'] == 'running'
            _call_result(root, tid)
        return observed

    with monkeypatch.context() as racing:
        racing.setattr(task_results, 'load_task_result', settle_after_read)
        assert maintenance.run_job(root, retirement.JOB)['state'] == 'done'
    row = maintenance_jobs.job(root, retirement.JOB)
    assert journal.exists() and not row.get('call_wire_waiting')
    assert row['next_due'] <= time.time() and retirement.JOB in maintenance.due(root)
    _call_queue(root, ['racing'])  # terminal alone is not proof of exit
    assert maintenance.run_job(root, retirement.JOB)['state'] == 'done'
    row = maintenance_jobs.job(root, retirement.JOB)
    assert row['call_wire_waiting'] == ['racing'] and retirement.JOB not in maintenance.due(root)
    _call_result(root, 'racing')
    assert maintenance_jobs.job(root, retirement.JOB) == row, 'a repeat terminal does not wake history'
    _call_queue(root)
    assert maintenance.run_job(root, retirement.JOB)['state'] == 'done' and not journal.exists()


def test_a_waiting_journal_written_again_is_young_and_owes_its_own_age(root):
    """#3793: the task of a waiting journal ran and settled again: the journal is young, its terminal write owes that
    age, and a child already running drops the name."""
    from ouroboros import maintenance, maintenance_jobs
    from ouroboros import maintenance_retirement as retirement

    journal = _wire(root, 'again', 'first wire\n')
    _call_queue(root, ['again'])
    _call_result(root, 'again')
    assert maintenance.run_job(root, 'runtime_retirement')['state'] == 'done'
    row = maintenance_jobs.job(root, 'runtime_retirement')
    assert row['call_wire_waiting'] == ['again']
    with journal.open('a', encoding='utf-8') as handle:
        handle.write(_wire_record("a continuation's wire"))
    _call_result(root, 'again')
    own_age = journal.stat().st_mtime + retirement.get_gc_retention_days() * 86400
    earliest = min(due for due in (row.get('next_due'), own_age) if due is not None)
    assert maintenance_jobs.job(root, 'runtime_retirement')['next_due'] == pytest.approx(earliest, rel=0, abs=1e-6)
    assert maintenance.run_job(root, 'runtime_retirement')['state'] == 'done'
    row = maintenance_jobs.job(root, 'runtime_retirement')
    assert 'call_wire_waiting' not in row and journal.exists()
    assert row['next_due'] == pytest.approx(earliest, rel=0, abs=1e-6)


def test_the_age_only_retirers_run_again_on_a_later_pass_and_trees_wait_out_a_recovery_gap(root, monkeypatch):
    from ouroboros import maintenance_jobs, maintenance_retirement, subagent_worktrees
    from ouroboros.retention import get_gc_retention_days

    def observations():
        rows = (root / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()
        return sum(json.loads(row).get("type") == "memory_journal_observation" for row in rows)

    for name in ("prune_orphans", "prune_execution_snapshots"):
        monkeypatch.setattr(subagent_worktrees, name, lambda *a, **k: pytest.fail("working copies on a reconcile pass"))
    write_task_result(root, "settled", "completed", result="done", ts="2000-01-01T00:00:00+00:00")
    tree = _aged(root / "task_trees" / "settled" / "blackboard.jsonl").parent
    service = _aged(root / "services" / "settled" / "service.log")
    first = [_aged(root / "uploads" / "screenshots" / "first.png"),
             _aged(root / "state" / "code_intel" / "stale-root" / "inventory.json", "{}"),
             _aged(root / "state" / "extension_reconcile" / "failed" / "skill.json", "{}"),
             _aged(root / "state" / "delegate_supervision" / "settled.json", "{}")]

    sm._startup_prune_sweeps(preserve_task_sources=True, recovery_report={"errors": ["ownership unknown"]})
    assert observations() == 1 and all(path.exists() for path in first), "boot observes and prunes nothing"
    _reconcile_pass(monkeypatch)
    assert not any(path.exists() for path in first)
    assert tree.exists() and service.exists(), "a startup recovery gap keeps task trees and service logs"

    later = [_aged(root / "uploads" / "screenshots" / "later.png"),
             _aged(root / "state" / "delegate_supervision" / "settled.json", "{}")]
    stamp = time.time()
    for path in later:
        os.utime(path, (stamp, stamp))
        maintenance_retirement.artifact_changed(root, timestamp=stamp)
    deadline = stamp + get_gc_retention_days() * 86400
    assert maintenance_jobs.job(root, "runtime_retirement")["next_due"] == deadline
    _reconcile_pass(monkeypatch)
    assert all(path.exists() for path in later), "publication schedules age eligibility, not immediate deletion"
    with monkeypatch.context() as clock:
        clock.setattr("ouroboros.retention.time.time", lambda: deadline - 1)
        _reconcile_pass(monkeypatch)
        assert all(path.exists() for path in later)
        clock.setattr("ouroboros.retention.time.time", lambda: deadline + 1)
        _reconcile_pass(monkeypatch)
    assert not any(path.exists() for path in later), "the recorded deadline wakes retirement in the same process"
    assert tree.exists() and service.exists()
    assert observations() == 1, "the journal observation is boot's, never a pass's"

    sm._startup_prune_sweeps()  # the next generation, its recovery complete
    _reconcile_pass(monkeypatch)
    assert not tree.exists() and not service.exists()
    assert observations() == 2


@pytest.mark.parametrize('contended_at', [None, 'later_step', 'facts_write'])
def test_a_pass_whose_only_work_removed_a_task_tree_logs_it(root, monkeypatch, contended_at):
    """#3239: the tree step counts its removals under ``pruned``; a pass that removed nothing else still logs them."""
    from ouroboros import maintenance, maintenance_retirement, saved_state_retirement, store

    def retirements():
        rows = (root / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()
        return [event for event in map(json.loads, rows) if event.get("type") == "runtime_retirement"]

    write_task_result(root, "settled", "completed", result="done", ts="2000-01-01T00:00:00+00:00")
    tree = _aged(root / "task_trees" / "settled" / "blackboard.jsonl").parent
    sm._startup_prune_sweeps()  # recovery complete: the gate is open
    if contended_at is None:
        _reconcile_pass(monkeypatch)
    else:
        reason = 'permission' if contended_at == 'later_step' else 'contention'

        def refuse(*_args, **_kwargs):
            assert not tree.exists(), 'the removal preceded the refusal'
            raise store.StoreBusy('injected refusal', lock_name=store.LOCK_NAME, reason=reason)

        with monkeypatch.context() as busy:
            if contended_at == 'later_step':
                busy.setattr(saved_state_retirement, 'prune_worked_copies', refuse)
            else:
                busy.setattr(maintenance_retirement, '_save_facts', refuse)
            result = maintenance.run(root, lane='ordinary')['jobs']['runtime_retirement']
            assert result['state'] == 'pending' and (result['lock'], result['reason']) == (store.LOCK_NAME, reason)
        assert 'runtime_retirement' in maintenance.due(root, lane='ordinary'), 'the interrupted work remains owed'
    assert not tree.exists()
    [event] = retirements()
    assert [row["root_task_id"] for row in event["reports"]["task_trees"]["pruned"]] == ["settled"]
    assert event["errors"] == []
    if contended_at:
        assert maintenance.run_job(root, 'runtime_retirement')['state'] == 'done'
        assert [row for row in retirements() if row['reports'].get('task_trees', {}).get('pruned')] == [event]


def test_a_generation_closed_between_two_reconcile_prunes_starts_no_further_one(root, monkeypatch):
    from ouroboros import code_intelligence, delegate_state_sweep, skill_uninstall_state

    closed, calls = threading.Event(), []

    def first(_root):
        calls.append("delegate")
        closed.set()
        return {}

    monkeypatch.setattr(delegate_state_sweep, "sweep_settled_delegate_state", first)
    monkeypatch.setattr(skill_uninstall_state, "sweep_uninstalled_skill_state", lambda _root: calls.append("skills") or {})
    monkeypatch.setattr(code_intelligence, "prune_stale_code_intel_roots", lambda _root: calls.append("caches") or {})
    from ouroboros.maintenance import run_job
    run_job(root, "runtime_retirement", should_stop=closed.is_set)
    assert calls == ["delegate"], "the generation closed: no further retirer starts"
    run_job(root, "runtime_retirement")
    assert calls == ["delegate", "delegate", "skills", "caches"], "an open generation runs every step"


RETIRERS = ("_prune_worktrees", "_prune_delegated_snapshots", "_prune_engine_runtimes", "_release_finished_scratch",
            "_record_engine_pass", "_prune_review_checkouts")
COPY_PASS, REVIEW_PASS = "copy-retirement", "review-copy-retirement"


@pytest.fixture
def open_generation(root, monkeypatch):
    """Only a pass's own generation token closes it here (another test's stop of the process does not)."""
    monkeypatch.setattr(sm, "_stop_requested", lambda stop_event=None: stop_event is not None and stop_event.is_set())


@pytest.fixture
def custody_pass(open_generation, monkeypatch):
    """The 600 s custody pass with its reaping and delegated-run steps idle."""
    from ouroboros import claudexor_daemon, claudexor_exit_facts, process_custody, process_scope, terminal_projection

    monkeypatch.setattr(terminal_projection, "reconcile_terminal_projections", lambda *_a: None)
    monkeypatch.setattr(claudexor_daemon, "get_owned_daemon", lambda: SimpleNamespace(
        clear_start_failure_latch=lambda *, cleared_by: False))
    monkeypatch.setattr(process_custody, "reap_orphaned_processes", lambda *a, **k: [])
    monkeypatch.setattr(process_scope, "settle_task_scopes", lambda *a, **k: None)
    monkeypatch.setattr(claudexor_exit_facts, "refresh_route_health", lambda: None)
    monkeypatch.setattr(sm, "_installed_skill_names", lambda: None)
    monkeypatch.setattr(sm, "_reconcile_delegated_runs", lambda *a, **k: None)
    monkeypatch.setattr(sm, "_cursor_refresh_settled_terminals", lambda *a, **k: None)

    def run(stop_event=None):
        latch = threading.Lock()
        latch.acquire()
        sm._run_periodic_custody_sweep(stop_event, latch)
        assert not latch.locked()
    return run


def _recorded_retirers(monkeypatch, inside=None):
    """Every retirer replaced by a recorder; the names entered, in order (``inside(name)`` then runs in it)."""
    entered = []
    for name in RETIRERS:
        def retire(*_args, _name=name, **_kwargs):
            entered.append(_name)
            if inside is not None:
                inside(_name)
        monkeypatch.setattr(sm, name, retire)
    return entered


def _finished_copy_pass(name, stop_event=None):
    """One pass of a finished-copy duty as the tick starts it, on this thread, under a latch of its own."""
    latch = threading.Lock()
    latch.acquire()
    sm._run_terminal_duty(sm.DATA_DIR, name, latch, stop_event)
    assert not latch.locked()


def _wait_until(condition, seconds=10.0):
    deadline = time.monotonic() + seconds
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)
    return condition()


def test_the_custody_pass_calls_no_retirer_and_each_finished_copy_pass_runs_its_own_in_order(custody_pass, monkeypatch):
    entered = _recorded_retirers(monkeypatch)
    custody_pass()
    assert entered == [], "the custody pass retires no copy: a finished copy never waits behind its delegated reconcile"
    _finished_copy_pass(COPY_PASS)
    assert entered == list(RETIRERS[:5])
    entered.clear()
    _finished_copy_pass(REVIEW_PASS)
    assert entered == ["_prune_review_checkouts"]

    entered.clear()
    closed = threading.Event()
    closed.set()
    for name in (COPY_PASS, REVIEW_PASS):
        _finished_copy_pass(name, closed)
    assert entered == [], "a closed generation starts no retirer"
    closing = threading.Event()
    monkeypatch.setattr(sm, "_prune_delegated_snapshots", lambda *_a: entered.append("snapshots") or closing.set())
    _finished_copy_pass(COPY_PASS, closing)
    assert entered == ["_prune_worktrees", "snapshots"], "the generation closed mid-pass: no further retirer starts"


def test_the_copy_retirement_pass_hands_its_retirers_the_supervisor_probe_and_its_generation_token(
        root, open_generation, monkeypatch):
    from ouroboros import copy_environments, delegate_custody, subagent_worktrees, workspace_preflight
    import supervisor.queue as queue

    def probe(_task_id):
        return False

    calls, stops = [], {}
    monkeypatch.setattr(queue, "task_settlement_liveness", probe)
    monkeypatch.setattr(sm, "_prune_engine_runtimes", lambda: None)
    monkeypatch.setattr(sm, "_record_engine_pass", lambda: None)
    monkeypatch.setattr(delegate_custody, "custody_log_unreadable", lambda _root: False)
    monkeypatch.setattr(delegate_custody, "open_snapshot_ids", lambda _root: {"snapshot-open"})

    def worktrees(*, live, reasons, stop):
        calls.append(("worktrees", live, reasons))
        stops["worktrees"] = stop
        return {"removed": 0, "kept": 1}

    def snapshots(open_ids, *, stop):
        calls.append(("snapshots", open_ids))
        stops["snapshots"] = stop
        return {"removed": [], "kept": []}

    def environments(data_root, live, *, stop):
        calls.append(("environments", data_root, live))
        stops["environments"] = stop
        return {"removed": [], "kept": 0, "errors": 0}

    def scratch(data_root, live, *, stop):
        calls.append(("scratch", data_root, live))
        stops["scratch"] = stop
        return {"released": [], "holds": [], "errors": []}

    monkeypatch.setattr(subagent_worktrees, "prune_orphans", worktrees)
    monkeypatch.setattr(subagent_worktrees, "prune_execution_snapshots", snapshots)
    monkeypatch.setattr(copy_environments, "prune_environments", environments)
    monkeypatch.setattr(workspace_preflight, "release_finished_scratch", scratch)

    generation = threading.Event()
    _finished_copy_pass(COPY_PASS, generation)
    _finished_copy_pass(COPY_PASS, generation)
    assert calls == [("worktrees", probe, {}), ("snapshots", {"snapshot-open"}), ("environments", root, probe),
                     ("scratch", root, probe)] * 2
    assert len(stops) == 4 and not any(stop() for stop in stops.values()), "an open generation ends no retirer's walk"
    generation.set()
    assert all(stop() for stop in stops.values()), "each walk ends once the pass's own generation closed"


def test_the_review_copies_pass_hands_its_prune_its_generation_token(root, open_generation, monkeypatch):
    """The review copies' prune can walk for hours: the ``stop`` it is handed answers for its pass's own generation,
    open while that is and closed once it closed (a prune without it would walk on through its generation's end)."""
    from ouroboros import review_checking_prune

    stops = []
    monkeypatch.setattr(sm, "_startup_live_task_ids", lambda _root, include_pending=False: set())
    monkeypatch.setattr(review_checking_prune, "prune_review_checkouts",
                        lambda _root, _live, *, views_since, stop: stops.append(stop) or {"rested": True})
    generation = threading.Event()
    _finished_copy_pass(REVIEW_PASS, generation)
    [stop] = stops
    assert stop() is False, "an open generation ends no walk"
    generation.set()
    assert stop() is True, "the walk ends once the pass's own generation closed"


@pytest.fixture
def idle_tick(custody_pass, monkeypatch):
    """A supervisor tick on which only the three 600 s duties can be due, each under a latch of this test's own (a
    pass another test left running holds the process's). ``tick(custody_due)`` returns which of the three it started;
    the stall rows it queues stay queued (no display pass writes them); every thread it started is joined at the end."""
    from ouroboros import subscription_census
    from supervisor import queue, schedule_time, schedule_watch

    now, threads = time.time(), []
    monkeypatch.setattr(sm, "_LAST_CANCEL_INTENT_SWEEP", [now])
    monkeypatch.setattr(sm, "_LAST_COLD_CUSTODY_SWEEP", [now])
    monkeypatch.setattr(sm, "_DELIVERY_WAKE", threading.Event())
    monkeypatch.setitem(subscription_census._PASS, "dispatched", now)
    monkeypatch.setattr(sm, "_tick_maintenance_child", lambda: None)
    monkeypatch.setattr(sm, "dispatch_display_projections", lambda ctx=None: None)
    for module, due in ((schedule_time, "pass_due"), (schedule_watch, "reads_due")):
        monkeypatch.setattr(module, due, lambda *_a: False)
    monkeypatch.setattr(queue, "RUNNING", {})
    monkeypatch.setattr(queue, "PENDING", [])
    monkeypatch.setattr(queue, "BUDGET_ROOT_FENCES", {})
    monkeypatch.setattr(sm, "_DUTIES", {})
    monkeypatch.setattr(sm, "_CUSTODY_SWEEP_LOCK", threading.Lock())
    monkeypatch.setattr(sm, "_COPY_RETIREMENT_LOCKS", {name: threading.Lock() for name in sm._COPY_RETIREMENT_LOCKS})
    monkeypatch.setattr(sm, "_LAST_COPY_RETIREMENT", dict.fromkeys(sm._LAST_COPY_RETIREMENT, 0.0))

    def tracked(**kwargs):
        threads.append(threading.Thread(**kwargs))
        return threads[-1]

    monkeypatch.setattr(sm, "threading", SimpleNamespace(Thread=tracked))

    def tick(custody_due=False, stop_event=None):
        before = len(threads)
        sm._periodic_supervisor_maintenance([0.0 if custody_due else time.time()], [time.time()], stop_event=stop_event)
        return [thread.name for thread in threads[before:] if thread.name in ("custody-maintenance", COPY_PASS, REVIEW_PASS)]

    yield tick
    for thread in threads:
        thread.join(10)
    assert not [thread.name for thread in threads if thread.is_alive()]


def _due_again(*names):
    for name in names:
        sm._LAST_COPY_RETIREMENT[name] = 0.0


def _resting(name):
    return _wait_until(lambda: not sm._COPY_RETIREMENT_LOCKS[name].locked())


def test_helper_copies_leave_while_the_custody_pass_and_the_review_copies_pass_still_run(idle_tick, monkeypatch):
    """Working case of the copy-retirement duty: the custody pass stands inside its delegated reconcile and the review
    copies' pass inside its prune; a due tick still starts the copy-retirement pass and its retirers run to the end,
    then again at its next cadence."""
    reconciling, pruning, release = threading.Event(), threading.Event(), threading.Event()

    def reconcile(*_args, **_kwargs):
        reconciling.set()
        assert release.wait(20), "the test releases the custody pass"

    def inside(name):
        if name == "_prune_review_checkouts":
            pruning.set()
            assert release.wait(20), "the test releases the review copies' pass"

    monkeypatch.setattr(sm, "_reconcile_delegated_runs", reconcile)
    entered = _recorded_retirers(monkeypatch, inside)
    try:
        assert idle_tick(custody_due=True) == ["custody-maintenance", COPY_PASS, REVIEW_PASS]
        assert reconciling.wait(10) and pruning.wait(10) and _resting(COPY_PASS)
        assert [name for name in entered if name != "_prune_review_checkouts"] == list(RETIRERS[:5])
        assert sm._CUSTODY_SWEEP_LOCK.locked() and sm._COPY_RETIREMENT_LOCKS[REVIEW_PASS].locked()
        _due_again(COPY_PASS)
        assert idle_tick() == [COPY_PASS] and _resting(COPY_PASS)
        assert [name for name in entered if name != "_prune_review_checkouts"] == list(RETIRERS[:5]) * 2
    finally:
        release.set()


def test_review_copies_leave_while_the_custody_pass_still_reconciles(idle_tick, monkeypatch):
    """Working case of the review-copy-retirement duty: the custody pass stands inside its delegated reconcile."""
    reconciling, release = threading.Event(), threading.Event()

    def reconcile(*_args, **_kwargs):
        reconciling.set()
        assert release.wait(20), "the test releases the custody pass"

    monkeypatch.setattr(sm, "_reconcile_delegated_runs", reconcile)
    entered = _recorded_retirers(monkeypatch)
    try:
        assert REVIEW_PASS in idle_tick(custody_due=True)
        assert reconciling.wait(10) and _resting(REVIEW_PASS)
        assert "_prune_review_checkouts" in entered and sm._CUSTODY_SWEEP_LOCK.locked()
    finally:
        release.set()


@pytest.mark.parametrize("duty, standing", [(COPY_PASS, "_prune_worktrees"), (REVIEW_PASS, "_prune_review_checkouts")])
def test_a_finished_copy_pass_still_running_starts_no_second_one_and_journals_its_stall_once(idle_tick, monkeypatch, duty,
                                                                                            standing):
    """Blocked case of each new duty: the pass still running holds its latch, so a due tick starts no second pass
    of it while the other duty's pass starts freely, and once it has outlived its cadence its stall is journaled
    once, not on every due tick."""
    from ouroboros import display_projections, update_generation_facts

    stood, release, counted = threading.Event(), threading.Event(), []
    monkeypatch.setattr(update_generation_facts, "observe_duty_overrun", counted.append)
    other = REVIEW_PASS if duty == COPY_PASS else COPY_PASS

    def inside(name):
        if name == standing:
            stood.set()
            assert release.wait(20), "the test releases the standing pass"

    entered = _recorded_retirers(monkeypatch, inside)
    try:
        assert idle_tick() == [COPY_PASS, REVIEW_PASS]
        assert stood.wait(10) and _resting(other)
        _due_again(COPY_PASS, REVIEW_PASS)
        assert idle_tick() == [other] and _resting(other), "a due tick starts no second pass of the duty still running"
        assert not counted and not display_projections._ROWS, "due again, but the pass has not yet run a cadence"
        sm._DUTIES[id(sm._COPY_RETIREMENT_LOCKS[duty])]["since"] -= sm.CUSTODY_SWEEP_SEC + 1
        for _tick in range(2):
            _due_again(duty)
            assert idle_tick() == []
        rows = [(row["type"], row["duty"], row["cadence_sec"]) for _line, row in display_projections._ROWS]
        assert rows == [("host_duty_stall", duty, sm.CUSTODY_SWEEP_SEC)] and counted == [duty], "once, not per due tick"
        assert entered.count(standing) == 1 and sm._COPY_RETIREMENT_LOCKS[duty].locked()
    finally:
        release.set()


def test_a_closed_generation_starts_no_finished_copy_pass(idle_tick, monkeypatch):
    entered = _recorded_retirers(monkeypatch)
    closed = threading.Event()
    closed.set()
    assert idle_tick(custody_due=True, stop_event=closed) == [] and entered == []
    assert idle_tick() == [COPY_PASS, REVIEW_PASS], "the same tick of an open generation starts both"
    assert _resting(COPY_PASS) and _resting(REVIEW_PASS) and entered
