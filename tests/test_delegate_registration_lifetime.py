"""Engine registration lifetime follows the host's continuation authority."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import delegate_collection, delegate_custody as custody
from ouroboros.delegate_continuation import bind_continuation
from ouroboros.delegate_custody_reconcile import retire_registrations
from ouroboros.owner_continue import binding_sha
from tests._bound_registration import ROOT, STORE, BoundRegistry, owner_facts
from tests._review_registration_shared import _review_once, registered_review as __registered_review
from tests._review_session_route_shared import fake_route as __fake_route
from tests._store_shared import seed_result, unreadable_result
from tests.test_delegate_workspace_hold import w, x, _owned_gateway_uses_each_test_transport  # noqa: F401

fake_route, registered_review = __fake_route, __registered_review  # fixtures named by test parameters, without an F811


class Gateway(BoundRegistry):
    def __init__(self):
        self.removed = []

    def handshake(self):
        return {}

    def release_registered(self, project_id):
        self.removed.append(project_id)
        return "released"

    def get_run(self, run_id):  # a still-owed receipt is re-read by the ordinary collector
        return {"summary": {"state": "cancelled", "spendUsd": 0, "spendEstimated": False}}

    def close(self):
        pass


def result(root, tid, **fields):
    path = root / 'task_results' / f'{tid}.json'
    path.parent.mkdir(exist_ok=True)
    seed_result(root, tid, {'_schema_version': 1, 'task_id': tid,
                               'status': 'completed', **fields})


def seed(root, *, task_id='owner', root_task_id='', source='', project='project', run_id='run', invocation_id='',
         registration_root=ROOT):
    row = custody.RunCustody(run_id=run_id, task_id=task_id, root_task_id=root_task_id, invocation_id=invocation_id,
                            route_id='route', model='model', project_id=project,
                            project_owned=True, **owner_facts(root=registration_root), source=source, ledger_root=str(root))
    assert custody.record_started(root, row, shape={'access': 'readonly', 'mode': 'ask'})
    return row


def settle(root, gateway, row, *, collect=True):
    assert custody.settle_run(root, gateway, row, {'summary': {
        'state': 'cancelled', 'spendUsd': 0, 'spendEstimated': False}})['settled']
    if collect:
        collected(root, gateway, row.run_id)


def collected(root, gateway, run_id):
    """The body's collector took its turn at the settled run's answer, as it does within a tick."""
    delegate_collection.collect_terminal(root, run_id, gateway=gateway)


def sweep(root, gateway, live, handles=()):
    """The periodic settlement pass, which walks no registration (#5845), then the duty that does."""
    removed = list(gateway.removed)
    custody.reconcile_orphaned_runs(root, live, gateway_factory=lambda: gateway, recoverable_handles=set(handles))
    assert gateway.removed == removed, 'the settlement pass retired a registration no caller named'
    retire_registrations(root, lambda: (live, set(handles)), gateway_factory=lambda: gateway)


def test_a_busy_store_under_the_last_hold_keeps_the_ordinary_duty_without_a_failed_release(tmp_path, monkeypatch):
    from contextlib import closing, contextmanager

    from ouroboros import delegate_custody_current as current, delegate_workspace_hold as hold, store
    from ouroboros.delegate_custody_usage import project_retirement_lock
    from ouroboros.delegate_registration_policy import engine_facts
    from tests._store_journal_shared import exclusive_hold, use_journal
    from tests.test_delegate_workspace_hold import _rows

    use_journal(monkeypatch, 'PERSIST')
    gateway = Gateway()
    row = seed(tmp_path)
    result(tmp_path, 'owner', status='running')
    settle(tmp_path, gateway, row)
    result(tmp_path, 'owner')
    lock, blocked = hold.workspace_lock, []

    @contextmanager
    def workspace_lock(root, engine, *, timeout_sec=None):
        with lock(root, engine, timeout_sec=timeout_sec):
            if not blocked:
                assert timeout_sec == 0, 'the one hold of a release never waits'
                with closing(exclusive_hold(store.store_path(root), wait_sec=0)) as blocker:
                    blocked.append(True)
                    try:
                        yield
                    finally:
                        blocker.rollback()
            else:
                yield

    monkeypatch.setattr(hold, 'workspace_lock', workspace_lock)
    with project_retirement_lock(tmp_path, row.project_id, engine=row):
        outcome = custody.retire_registration_locked(tmp_path, gateway, row, live_task_ids=set())
    assert blocked == [True] and not gateway.removed
    assert outcome == (False, 'registration_store_busy')
    assert current.run(tmp_path, row.run_id).project_owned
    assert not _rows(tmp_path, custody.PROJECT_RETIRE_FAILED)
    assert not current.removal_status(tmp_path, row.project_id, engine_facts(gateway))[0]
    sweep(tmp_path, gateway, set())
    sweep(tmp_path, gateway, set())
    assert gateway.removed == [row.project_id] and not current.run(tmp_path, row.run_id).project_owned


@pytest.mark.parametrize('terminal', [
    {'status': 'completed'},
    {'status': 'cancelled', 'cancel_origin': {'source': 'owner_stop'}},
    {'status': 'failed', 'reason_code': 'budget_exhausted'},
])
def test_live_owner_can_continue_after_settlement_then_normal_finish_retires_once(tmp_path, terminal):
    gateway = Gateway()
    row = seed(tmp_path)
    result(tmp_path, 'owner', status='running')
    settle(tmp_path, gateway, row)
    assert gateway.removed == []
    sweep(tmp_path, gateway, {'owner'})
    assert gateway.removed == []
    facts, refusal, _ = bind_continuation(SimpleNamespace(task_id='owner'), tmp_path, 'run',
        actor={}, route=SimpleNamespace(route_id='route'),
        authority=SimpleNamespace(access='readonly'), target_root='')
    assert not refusal and facts['task_line'] == 'own'
    result(tmp_path, 'owner', **terminal)
    sweep(tmp_path, gateway, set())
    sweep(tmp_path, gateway, set())
    assert gateway.removed == ['project']


def test_retry_successor_keeps_predecessor_registration(tmp_path):
    gateway = Gateway()
    row = seed(tmp_path)
    result(tmp_path, 'owner', superseded_by='retry', retry_task_id='retry')
    result(tmp_path, 'retry', status='running', root_task_id='owner',
           supersedes_task_id='owner', original_task_id='owner', timeout_retry_from='owner')
    settle(tmp_path, gateway, row)
    sweep(tmp_path, gateway, {'retry'})
    assert gateway.removed == []
    result(tmp_path, 'retry', root_task_id='owner', supersedes_task_id='owner',
           original_task_id='owner', timeout_retry_from='owner')
    sweep(tmp_path, gateway, set())
    assert gateway.removed == ['project']


def test_timeout_retried_owner_releases_once_its_retry_finishes(tmp_path):
    # The production shape of a timeout retry (task_reaper): the predecessor row is
    # rewritten `interrupted` naming its retry, and only the retry settles later.
    gateway = Gateway()
    row = seed(tmp_path)
    result(tmp_path, 'owner', status='interrupted', reason_code='timeout_retry',
           superseded_by='retry', retry_task_id='retry')
    result(tmp_path, 'retry', status='running', supersedes_task_id='owner',
           original_task_id='owner', timeout_retry_from='owner')
    settle(tmp_path, gateway, row)
    sweep(tmp_path, gateway, {'retry'})
    assert gateway.removed == []
    result(tmp_path, 'retry', supersedes_task_id='owner', original_task_id='owner',
           timeout_retry_from='owner')
    sweep(tmp_path, gateway, set())
    assert gateway.removed == ['project']


@pytest.mark.parametrize('leaf, kept', [
    ({'status': 'failed', 'reason_code': 'worker_crash_signal'}, True),
    ({'status': 'completed', 'reason_code': 'round_limit'}, True),
    ({'status': 'completed'}, False),
])
def test_timeout_retried_owner_follows_the_card_offer_of_its_broken_retry(tmp_path, leaf, kept):
    # Before startup recovery heals the raw row, the card already offers Continue
    # from the retry leaf's technical end; the sweep must read the same offer.
    gateway = Gateway()
    row = seed(tmp_path)
    result(tmp_path, 'owner', status='interrupted', reason_code='timeout_retry',
           superseded_by='retry', retry_task_id='retry')
    result(tmp_path, 'retry', root_task_id='owner', supersedes_task_id='owner',
           original_task_id='owner', timeout_retry_from='owner', **leaf)
    settle(tmp_path, gateway, row)
    sweep(tmp_path, gateway, set())
    assert gateway.removed == ([] if kept else ['project'])


def test_root_offer_and_recorded_continue_chain_keep_child_run(tmp_path):
    gateway = Gateway()
    row = seed(tmp_path, task_id='child', root_task_id='root')
    result(tmp_path, 'child', parent_task_id='root', root_task_id='root')
    result(tmp_path, 'root', status='failed', reason_code='worker_crash_signal')
    settle(tmp_path, gateway, row)
    sweep(tmp_path, gateway, set())
    assert gateway.removed == []
    binding = {'predecessor_task_id': 'root', 'successor_task_id': 'next'}
    result(tmp_path, 'root', status='failed', reason_code='worker_crash_signal', continued_by={
        'successor_task_id': 'next', 'state': 'admitted', 'binding': binding,
        'binding_sha256': binding_sha(binding)})
    result(tmp_path, 'next', status='running')
    sweep(tmp_path, gateway, {'next'})
    assert gateway.removed == []
    result(tmp_path, 'next')
    sweep(tmp_path, gateway, set())
    assert gateway.removed == ['project']


@pytest.mark.parametrize('broken', [
    {'status': 'failed', 'reason_code': 'worker_crash_signal'},
    {'status': 'completed', 'reason_code': 'round_limit'},
    {'status': 'cancelled', 'cancel_origin': {'source': 'server_shutdown', 'reason': 'server_shutdown'}},
])
def test_technically_broken_continue_successor_keeps_its_offer(tmp_path, broken):
    # The owner pressed Continue, and the successor itself broke before it
    # continued the delegated run: its own card offers Continue again, so the
    # run's project must survive until that offer closes.
    gateway = Gateway()
    row = seed(tmp_path, task_id='child', root_task_id='root')
    result(tmp_path, 'child', parent_task_id='root', root_task_id='root')
    binding = {'predecessor_task_id': 'root', 'successor_task_id': 'next'}
    result(tmp_path, 'root', status='failed', reason_code='worker_crash_signal', continued_by={
        'successor_task_id': 'next', 'state': 'admitted', 'binding': binding,
        'binding_sha256': binding_sha(binding)})
    result(tmp_path, 'next', root_task_id='next', **broken)
    settle(tmp_path, gateway, row)
    sweep(tmp_path, gateway, set())
    assert gateway.removed == []
    result(tmp_path, 'next', root_task_id='next')  # an ordinary finish closes the offer
    sweep(tmp_path, gateway, set())
    assert gateway.removed == ['project']


@pytest.mark.parametrize('authority', ['missing', 'unknown_live', 'reserved'])
def test_unknown_authority_or_reserved_owner_keeps_registration(tmp_path, monkeypatch, authority):
    gateway = Gateway()
    row = seed(tmp_path)
    if authority != 'missing':
        result(tmp_path, 'owner')
    if authority == 'unreadable':
        unreadable_result(monkeypatch, 'owner')
        # Its bucket is unreadable too: the receipt stays owed in custody, never a stand-in row.
        assert not custody.settle_run(tmp_path, gateway, row, {'summary': {
            'state': 'cancelled', 'spendUsd': 0, 'spendEstimated': False}})['settled']
    else:
        settle(tmp_path, gateway, row)
    sweep(tmp_path, gateway, None if authority == 'unknown_live' else set(),
          {(row.task_id, row.run_id, row.invocation_id)} if authority == 'reserved' else ())
    assert gateway.removed == []
    assert custody.replay(tmp_path)['run'].project_owned


@pytest.mark.parametrize('adopter', [False, True])
@pytest.mark.parametrize('read, released', [('not_yet', False), ('transient', False), ('older_final', False),
                                            ('final', True), ('whole', True), ('final_beside_a_passing_failure', True),
                                            ('saved_final_gone', True)])
def test_an_ended_run_whose_answer_is_still_to_be_read_keeps_its_registration(tmp_path, read, released, adopter):
    """An ordinary run settled, its task line over: even a short final may have an earlier part that only the collector's
    read returns, and after a release there is nothing left to read. The registration stays until the answer is kept here
    or that read ended for good; an end that belongs to an earlier final says nothing about this one. What failed beside
    the output, or before the collector got to it, never keeps the registration for ever."""
    from ouroboros import delegate_capture_attempt as capture, delegate_custody_current as current

    gateway = Gateway()
    row = seed(tmp_path)
    if adopter:  # another task's run under the same registration: not its creator
        settle(tmp_path, gateway, row)
        row = custody.RunCustody(run_id='adopter', task_id='owner', project_id='project', daemon_store_id=STORE,
                                 ledger_root=str(tmp_path), route_id='route', model='model')
        assert custody.record_started(tmp_path, row, shape={'access': 'readonly', 'mode': 'ask'})
    result(tmp_path, 'owner')

    def ended(text):
        return custody.settle_run(tmp_path, gateway, row, {
            'summary': {'state': 'succeeded', 'spendUsd': 0, 'spendEstimated': False},
            'primaryOutput': {'path': 'final/answer.md', 'text': text, 'bytes': len(text), 'truncated': False}})

    assert ended('the end')['settled']
    if read not in ('not_yet', 'whole'):
        entry = current.run(tmp_path, row.run_id)
        output = {} if read == 'saved_final_gone' else {'terminal_sha': entry.terminal_source['sha256'], 'generation': 'body',
                                                        'retry': 'transient' if read == 'transient' else 'changed_input'}
        assert capture.record_attempt(tmp_path, entry, output=output, generation='body',
                                      retry='changed_input' if read in ('final', 'older_final') else 'transient')
    if read == 'older_final':
        ended('another end')
    if read == 'whole':
        collected(tmp_path, gateway, row.run_id)
    sweep(tmp_path, gateway, set())
    assert gateway.removed == (['project'] if released else [])


@pytest.mark.parametrize('engine', ['gone', 'away'])
def test_a_vanished_final_ends_the_wait_only_once_the_engine_has_no_such_run(tmp_path, engine):
    """The first read of the answer failed for a passing reason; later the saved final itself is gone. While the engine
    cannot be asked its run may still hold the answer, and the registration stays. Once the engine says that it has no
    such run, nothing is left to wait for."""
    from ouroboros import delegate_capture_attempt as capture, delegate_custody_current as current
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from tests._shared import run_absent_in

    class Unread(Gateway):
        def get_run(self, run_id, **_kw):
            raise run_absent_in(STORE) if engine == 'gone' else ClaudexorUnavailable('daemon_unreachable', 'away')

    gateway = Unread()
    row = seed(tmp_path)
    result(tmp_path, 'owner')
    settle(tmp_path, gateway, row, collect=False)
    entry = current.run(tmp_path, 'run')
    assert capture.record_attempt(tmp_path, entry, generation='body', retry='transient', output={
        'terminal_sha': entry.terminal_source['sha256'], 'generation': 'body', 'retry': 'transient'})
    sweep(tmp_path, gateway, set())
    assert gateway.removed == []
    [saved] = [path for path in tmp_path.rglob('*') if path.is_file() and 'delegated-terminal-run' in path.name]
    saved.unlink()
    delegate_collection.collect_terminal(tmp_path, 'run', gateway=gateway, generation='next body', background=True)
    assert ('output' in current.run(tmp_path, 'run').collection_attempt) is (engine == 'away')
    sweep(tmp_path, gateway, set())
    assert gateway.removed == (['project'] if engine == 'gone' else [])


@pytest.mark.parametrize('invocation', ['inv-a', ''])
def test_reserved_handle_keeps_only_its_registration_until_released(tmp_path, invocation):
    """A reservation keeps its ended run's own registration, not every project in the store: another project's
    registration of the very folder that run worked in goes."""
    from ouroboros import delegate_custody_current as current, store

    roots = {'project-a': ROOT + '-a', 'project-b': ROOT + '-b'}

    class TwoRegistrations(Gateway):
        def registered_root(self, project_id):
            return roots.get(project_id)

        def release_registered(self, project_id):
            roots.pop(project_id)  # this registration exists and is released once
            return super().release_registered(project_id)

    gateway = TwoRegistrations()
    root_a, root_b = roots.values()
    for name, root, folder in (('a', root_a, root_b), ('b', root_b, root_b)):
        assert custody.record_start_requested(tmp_path, task_id='owner', project_id='project-' + name,
            invocation_id='inv-' + name, daemon_store_id=STORE, request={
                'prompt': 'Work', 'scope': {'kind': 'project', 'root': root}, 'execution': {'workspaceRoot': folder}})
    rows = [seed(tmp_path, run_id='run-' + name, invocation_id='inv-' + name, project='project-' + name,
                 registration_root=root) for name, root in (('a', root_a), ('b', root_b))]
    result(tmp_path, 'owner')
    for row in rows:
        settle(tmp_path, gateway, row)
    with store.open_store(tmp_path, write=False) as txn:
        assert not txn.set_rows(current.OWED), 'each creator owns its registration by its own run'
    sweep(tmp_path, gateway, set(), {('owner', 'run-a', invocation)})
    assert gateway.removed == ['project-b']
    assert custody.replay(tmp_path)['run-a'].project_owned and not custody.replay(tmp_path)['run-b'].project_owned
    sweep(tmp_path, gateway, set())
    sweep(tmp_path, gateway, set())
    assert gateway.removed == ['project-b', 'project-a']


@pytest.mark.parametrize('handle', [('other', 'run', 'inv'), ('owner', 'run', 'other')])
def test_foreign_or_mismatched_invocation_reservation_does_not_keep_registration(tmp_path, handle):
    gateway = Gateway()
    row = seed(tmp_path, invocation_id='inv')
    result(tmp_path, 'owner')
    settle(tmp_path, gateway, row)
    sweep(tmp_path, gateway, set(), {handle})
    assert gateway.removed == ['project']


class ManyFolders(Gateway):
    def registered_root(self, project_id):
        return f"{ROOT}-{project_id.rpartition('-')[2]}"


def finished(root, gateway, n, *, ended=True, **fields):
    """An ended task whose settled run still owns the registration of a folder of its own."""
    folder, task = f'{ROOT}-{n}', fields.pop('task_id', f'done-{n}')
    assert custody.record_start_requested(root, task_id=task, project_id=f'project-{n}', invocation_id=f'inv-{n}',
                                          daemon_store_id=STORE, request={'prompt': 'Work', 'execution': {'workspaceRoot': folder}})
    row = seed(root, task_id=task, run_id=f'run-{n}', project=f'project-{n}', invocation_id=f'inv-{n}',
               registration_root=folder, **fields)
    result(root, task)
    if ended:
        settle(root, gateway, row)


def test_no_settlement_finish_or_restart_walks_the_installations_registrations(tmp_path, monkeypatch):
    """#5845, #5709: a Restart's reconcile and another task's finish end without one question about the registrations
    this installation still owns, however many; the duty of their own then retires every one."""
    from ouroboros import delegate_registration_policy as policy

    asked, use = [], policy.registration_use
    monkeypatch.setattr(policy, 'registration_use', lambda root, record, **kw: (
        asked.append(str(policy._fact(record, 'project_id'))), use(root, record, **kw))[1])
    gateway = ManyFolders()
    for n in range(3):
        finished(tmp_path, gateway, n)
    asked.clear()
    custody.reconcile_orphaned_runs(tmp_path, set(), gateway_factory=lambda: gateway, attach_remote=False)
    assert asked == [] and gateway.removed == []
    finished(tmp_path, gateway, 3, task_id='worker', ended=False)  # its run is still open: the finish settles it
    asked.clear()
    custody.reconcile_task_runs(tmp_path, 'worker', gateway_factory=lambda: gateway)
    assert custody.replay(tmp_path)['run-3'].settled
    collected(tmp_path, gateway, 'run-3')
    assert asked == [] and gateway.removed == []  # its own is continuable too, so it waits for the duty with the rest
    retire_registrations(tmp_path, lambda: (set(), ()), gateway_factory=lambda: gateway)
    assert sorted(gateway.removed) == ['project-0', 'project-1', 'project-2', 'project-3']


@pytest.mark.parametrize('ends', ['stopped', 'live_unknown'])
def test_the_registration_duty_ends_between_two_duties_and_a_later_pass_finishes(tmp_path, ends):
    """The duty asks again before each registration: a generation that stops, or a live set that cannot be read,
    leaves the rest owed; the current live ids decide, never those of the pass's start."""
    gateway = ManyFolders()
    for n in range(3):
        finished(tmp_path, gateway, n)

    def look():
        return (set(), ()) if not gateway.removed else None if ends == 'stopped' else (None, ())

    retire_registrations(tmp_path, look, gateway_factory=lambda: gateway)
    assert gateway.removed == ['project-0'] and custody.replay(tmp_path)['run-1'].project_owned
    retire_registrations(tmp_path, lambda: ({'done-2'} if len(gateway.removed) > 1 else set(), ()),
                         gateway_factory=lambda: gateway)
    assert gateway.removed == ['project-0', 'project-1']  # ``done-2`` came alive again before its turn
    retire_registrations(tmp_path, lambda: (set(), ()), gateway_factory=lambda: gateway)
    assert gateway.removed == ['project-0', 'project-1', 'project-2']


def test_legacy_review_without_an_invocation_keeps_immediate_retirement(tmp_path):
    gateway = Gateway()
    row = seed(tmp_path, source='review_substrate')
    settle(tmp_path, gateway, row)
    assert gateway.removed == ['project']


def test_an_addressed_skills_offer_still_holds_when_a_new_job_is_current(tmp_path):
    from types import SimpleNamespace

    from ouroboros.delegate_registration_policy import _current_skills_continue
    from ouroboros.review_continuation import continuable_seats
    from ouroboros.review_ledger import write_record, revise_record
    from ouroboros.skill_review_runner import _write_review_job, review_job_state_path

    wave, skill, task = 'rl-old-skill', 'test-helper', 'api_skill_review'
    entry = SimpleNamespace(task_id=task, run_id='stopped-A', request_event={'review_skill': skill, 'review_wave_id': wave})
    assignment = {'slot_id': 'seat', 'operation_id': 'operation-A'}
    job = review_job_state_path(tmp_path, skill)
    _write_review_job(job, {'wave_id': wave})
    assert _current_skills_continue(tmp_path, entry, assignment), 'the addressed current wave is still publishing'
    _write_review_job(job, {'wave_id': 'rl-new-skill'})
    assert not _current_skills_continue(tmp_path, entry, assignment), 'a different job proves nothing about missing A'
    seat = {'seat_id': 'seat', 'operation_id': 'operation-A', 'requested': {'route': 'agent_session'}, 'status': 'error',
            'operation_state': 'settled', 'failure_details': {'resumable': {'carriers': ['session']}},
            'outcome': {'usage_ref': {'delegated_run_id': entry.run_id}}}
    record = write_record(tmp_path, {'record_id': wave, 'review_wave_id': wave, 'task_id': task, 'surface': 'skill',
                                     'state': 'settled', 'verdict': {'aggregate': 'QUORUM_FAILED'},
                                     'subject': {'skill': skill}, 'rows': [seat]})
    assert [offer['continues_run'] for offer in continuable_seats(record)] == [entry.run_id]
    assert _current_skills_continue(tmp_path, entry, assignment), 'B cannot revoke the addressable offer from A'
    revise_record(tmp_path, wave, lambda old: {**old, 'rows': [{**seat, 'status': 'responded'}]})
    assert not _current_skills_continue(tmp_path, entry, assignment), 'a completed exact seat ends its hold'


def test_upgraded_system_review_keeps_its_preexisting_generic_terminal_reader(tmp_path):
    gateway = Gateway()
    assert custody.record_start_requested(tmp_path, task_id='owner', invocation_id='legacy-system', project_id='project',
        daemon_store_id=STORE, source='deep_self_review', request={'prompt': 'Before a review operation was recorded'})
    row = seed(tmp_path, source='deep_self_review', invocation_id='legacy-system')
    result(tmp_path, row.task_id)
    settle(tmp_path, gateway, row, collect=False)
    custody._CUSTODY.clear()
    retire_registrations(tmp_path, lambda: (set(), ()), gateway_factory=lambda: gateway)
    assert not gateway.removed and not custody.replay(tmp_path)[row.run_id].output_source
    delegate_collection.collect_terminal(tmp_path, row.run_id, gateway=gateway)
    settled = custody.replay(tmp_path)[row.run_id]
    assert not settled.review_owned and settled.output_source and settled.output_complete
    retire_registrations(tmp_path, lambda: (set(), ()), gateway_factory=lambda: gateway)
    assert gateway.removed == ['project']


def _review_reader(root, gateway, task, token, *, owns=False, settled=True, max_seconds=0, **window):
    op = f'op-{token}'
    assert custody.record_start_requested(root, task_id=task, project_id='project', invocation_id=token,
        daemon_store_id=STORE, operation_id=op, slot_id=token, surface='result_review', source='review_substrate',
        request={'prompt': 'Read', **({'maxSeconds': max_seconds} if max_seconds else {})}, **window)
    facts = owner_facts() if owns else {'daemon_store_id': STORE}
    row = custody.RunCustody(task_id=task, run_id=token, invocation_id=token, project_id='project',
        source='review_substrate', route_id='route', project_owned=owns, ledger_root=str(root),
        max_seconds=max_seconds, **facts)
    assert custody.record_started(root, row, shape={'max_seconds': max_seconds})
    if settled:
        settle(root, gateway, row)
    return row


def _save_review_reader(root, row, *, resumable=False):
    from dataclasses import asdict

    from ouroboros.observability import persist_call
    from ouroboros.review_dispatch import review_operation_binding, review_reconciliation_identity
    from tests._review_session_route_shared import _agent_request, _agent_slot

    token, op = row.invocation_id, f'op-{row.invocation_id}'
    request = _agent_request(surface='result_review', task_id=row.task_id, retry_key='test-assignment')
    slot = _agent_slot(slot_id=token)
    request.reconciliation_identity = review_reconciliation_identity(
        request, [slot], root_task_id=row.root_task_id or row.task_id, contract='test-contract')
    assignment = review_operation_binding(request, slot, op)
    persist_call(root, task_id=row.task_id, call_id=f'{op}_prompt', call_type='test_review_prompt',
                 manifest={'review_operation_binding': assignment}, payload={'request': asdict(request), 'slot': asdict(slot)})
    binding = {**assignment, 'pending_invocation_id': token}
    outcome = {'operation_state': 'settled', 'recovery_binding': binding, 'operation_id': op, 'slot_id': token}
    if resumable:
        outcome['failure_details'] = {'resumable': {'cause': 'test_stop', 'carriers': ['session']}}
    persist_call(root, task_id=row.task_id, call_id=f'{op}_response', call_type='test_review_response',
                 manifest={'producer_complete': True, 'review_operation_binding': binding},
                 payload={'producer_outcome': outcome, 'usage': {'delegated_run_id': row.run_id},
                          'message': {'session_transcript': 'complete retained evidence'}})


def test_settled_review_sharers_keep_the_creator_until_their_reads_end(tmp_path, monkeypatch):
    from ouroboros import review_state

    gateway = Gateway()
    owner = _review_reader(tmp_path, gateway, 'owner', 'first', owns=True)
    readers = [_review_reader(tmp_path, gateway, task, f'{task}-seat') for task in ('b', 'c', 'd')]
    for reader in readers:
        result(tmp_path, reader.task_id)
    for reader in (owner, *readers[:-1]):
        _save_review_reader(tmp_path, reader)
    custody.retire_project(tmp_path, gateway, owner)
    assert not gateway.removed
    # The last adopter's own output is due even after the author and other readers have finished.
    calls = _counting_full_reads(monkeypatch)
    loads, load = [], review_state._load_state_unlocked

    def counted(*a, **kw):
        loads.append(1)
        return load(*a, **kw)

    monkeypatch.setattr(review_state, '_load_state_unlocked', counted)
    sweep(tmp_path, gateway, set())
    assert not gateway.removed and len(calls) == 1 and len(loads) <= 1
    _save_review_reader(tmp_path, readers[-1])
    sweep(tmp_path, gateway, set())
    sweep(tmp_path, gateway, set())
    assert gateway.removed == ['project'] and len(loads) <= 2


def _absent(store=STORE):
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    error = ClaudexorUnavailable('http_404', 'no such run', status_code=404)
    error.problem = {'context': {'storeId': store}} if store else None
    return error


def _one_shot_readers(root, monkeypatch):
    """One panel's creator and adopter of a registration, both still running."""
    from ouroboros.tools.review_multi_model import review_request_task_id

    task, gateway = review_request_task_id(None), Gateway()
    monkeypatch.setattr('ouroboros.claudexor_daemon.read_owned_gateway', lambda: gateway)
    readers, seats = [], []
    for token in ('first', 'second'):
        readers.append(_review_reader(root, gateway, task, token, owns=not readers, settled=False))
        seats.append({'status': 'responded', 'operation_state': 'settled', 'operation_id': 'op-' + token, 'seat_id': token,
                      'outcome': {'usage_ref': {'delegated_run_id': token}}})
    return gateway, readers, seats


@pytest.mark.parametrize('missing', [0, 1], ids=['creator', 'adopter'])
def test_one_shot_absence_does_not_finish_the_other_read(tmp_path, monkeypatch, missing):
    from scripts.contributor_session_evidence import retire_review_registrations

    gateway, readers, seats = _one_shot_readers(tmp_path, monkeypatch)
    other = readers[1 - missing]
    settle(tmp_path, gateway, other)
    custody.close_absent_run(tmp_path, gateway, readers[missing], 'get_run_absent', absence=_absent())
    seats[missing].update(status='pending', operation_state='in_flight')
    record = {'task_id': '', 'state': 'pending', 'rows': seats}
    retire_review_registrations(tmp_path, record)
    assert not gateway.removed
    _save_review_reader(tmp_path, other)
    retire_review_registrations(tmp_path, {**record, 'state': 'settled', 'rows': seats[1:]})  # no creator in this panel
    assert not gateway.removed
    retire_review_registrations(tmp_path, record)
    assert gateway.removed == ['project']


@pytest.mark.parametrize('absent', [True, False], ids=['absent', 'read-missed-lock'])
def test_one_shot_retries_for_an_adopter_after_the_creators_start_was_refused(tmp_path, monkeypatch, absent):
    from ouroboros.delegate_custody_current import registration_snapshot
    from ouroboros.delegate_custody_usage import project_preparation, project_retirement_lock
    from ouroboros.delegate_registration_policy import retire_after_review_producer
    from ouroboros.review_session_custody import retire_orphaned_review_registration
    from ouroboros.tools.review_multi_model import review_request_task_id
    from scripts.contributor_session_evidence import retire_review_registrations

    task, gateway = review_request_task_id(None), Gateway()
    monkeypatch.setattr('ouroboros.claudexor_daemon.read_owned_gateway', lambda: gateway)
    assert custody.record_start_requested(tmp_path, task_id=task, project_id='project', invocation_id='creator',
        daemon_store_id=STORE, operation_id='op-creator', slot_id='creator', surface='result_review',
        source='review_substrate', project_owned=True, request={'prompt': 'Read'})
    row = _review_reader(tmp_path, gateway, task, 'adopter', settled=False)
    with project_preparation(tmp_path, row.project_id, row, 'neighbour'):  # a start in preparation: no release now
        assert not retire_orphaned_review_registration(custody, gateway, tmp_path, row.project_id,
            definite_refusal=True, reason='refused', invocation_id='creator', task_id=task, slot_id='creator',
            resolution=owner_facts()['project_resolution'])
        if absent:
            custody.close_absent_run(tmp_path, gateway, row, 'get_run_absent', absence=_absent())
        else:
            settle(tmp_path, gateway, row)
    if not absent:
        _save_review_reader(tmp_path, row)
        with project_retirement_lock(tmp_path, row.project_id, engine=row):
            retire_after_review_producer(tmp_path, row.run_id, {})
    assert registration_snapshot(tmp_path, row.project_id, row)[2]['invocation_id'] == 'creator'
    adopter = {'seat_id': 'adopter', 'operation_id': 'op-adopter', 'operation_state': 'in_flight' if absent else 'settled',
               'outcome': {'usage_ref': {'delegated_run_id': row.run_id}}}
    creator = {'seat_id': 'creator', 'operation_id': 'op-creator', 'operation_state': 'not_dispatched'}
    record = {'task_id': '', 'state': 'pending' if absent else 'settled', 'rows': [creator, adopter]}
    retire_review_registrations(tmp_path, {**record, 'rows': [{**creator, 'operation_id': 'other'}, adopter]})
    assert not gateway.removed
    retire_review_registrations(tmp_path, record)
    assert gateway.removed == ['project'] and registration_snapshot(tmp_path, row.project_id, row)[2] is None


@pytest.mark.parametrize('reply', ['own', 'foreign', 'unidentified', 'cancelled'])
def test_one_shot_releases_only_a_proven_absence_while_the_seat_is_pending(tmp_path, registered_review, reply):
    from ouroboros import review_ledger
    from ouroboros.delegate_custody_usage import project_preparation
    from ouroboros.delegate_registration_policy import engine_facts
    from ouroboros.review_operation import _collect_pending_row
    from ouroboros.tools.review_multi_model import review_request_task_id
    from scripts.contributor_session_evidence import retire_review_registrations
    from tests._terminal_answer_pair import B_PATH, meta
    from tests._usage_store_testing import ledger_rows

    engine, terminal = registered_review, registered_review.get_run

    def read(rid, **kw):
        if not engine.cancels:
            return {'lastSeq': 2, 'summary': {'state': 'running', 'id': rid, 'waitingOnUser': True}}
        if reply == 'cancelled':
            return terminal(rid, **kw)
        raise _absent({'own': engine.store_identity, 'foreign': 'other'}.get(reply))

    engine.get_run = read
    engine.detail['summary']['state'] = 'cancelled'
    engine.detail['primaryOutput'] = meta(B_PATH, engine.final, engine.final[:8])
    with project_preparation(tmp_path, 'proj-new', engine_facts(engine), 'neighbour'):  # no release at the close itself
        request, slot, actor = _review_once(tmp_path, review_request_task_id(None))
    record = review_ledger.build_wave_record({'triad_raw': [actor]}, surface='change').to_dict()
    [seat] = record['rows']
    assert record['state'] == 'pending' and seat['operation_state'] == 'in_flight'
    assert not actor['quorum_contribution'] and engine.cancels and not engine.removals
    for other in ({'operation_id': 'other'}, {'seat_id': 'other'}):
        retire_review_registrations(tmp_path, {**record, 'rows': [{**seat, **other}]})
    assert not engine.removals
    retire_review_registrations(tmp_path, record)
    retire_review_registrations(tmp_path, record)
    row = custody.replay(tmp_path)['run-1']
    assert engine.removals == (['proj-new'] if reply == 'own' else [])
    assert row.project_owned == (reply != 'own') and bool(row.closed_absent_store_id) == (reply == 'own')
    assert row.settled == (reply in ('own', 'cancelled')) and row.ledger_recorded == (reply == 'cancelled')
    assert bool(ledger_rows(tmp_path)) == (reply == 'cancelled')
    if reply == 'cancelled':
        recovered, fact = _collect_pending_row(tmp_path, request, slot, actor, None, {})
        assert fact == 'collected' and not recovered.quorum_contribution
        assert recovered.usage['partial_output']['text'] == engine.final and not engine.removals
    assert len(engine.start_requests) == 1


def test_last_reader_missed_the_lock_after_the_first_saw_it_pending(tmp_path, monkeypatch):
    from ouroboros import delegate_registration_policy as policy
    from scripts.contributor_session_evidence import retire_review_registrations

    gateway, readers, seats = _one_shot_readers(tmp_path, monkeypatch)
    for row in readers:
        settle(tmp_path, gateway, row)
    observe = policy.registration_use

    def competing_read(*args, **kwargs):
        use = observe(*args, **kwargs)
        monkeypatch.setattr(policy, 'registration_use', observe)
        assert use.in_use
        _save_review_reader(tmp_path, readers[1])
        policy.retire_after_review_producer(tmp_path, readers[1].run_id, {})
        return use

    monkeypatch.setattr(policy, 'registration_use', competing_read)
    _save_review_reader(tmp_path, readers[0])
    policy.retire_after_review_producer(tmp_path, readers[0].run_id, {})
    assert not gateway.removed
    retire_review_registrations(tmp_path, {'task_id': '', 'state': 'settled', 'rows': seats})
    assert gateway.removed == ['project']


@pytest.mark.parametrize('second', ['own_store', 'foreign_store', 'unknown_start', 'no_receipt', 'other_seat'])
def test_one_shot_reaches_its_second_start_by_its_own_receipt(tmp_path, monkeypatch, second):
    from contextlib import nullcontext

    from ouroboros.delegate_invocation import operation_record
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.observability import persist_call
    from ouroboros.tools.review_multi_model import review_request_task_id
    from scripts.contributor_session_evidence import retire_review_registrations

    task, gateway, foreign = review_request_task_id(None), Gateway(), second == 'foreign_store'
    monkeypatch.setattr('ouroboros.claudexor_daemon.read_owned_gateway', lambda: gateway)
    for token in ('refused', 'sent'):
        assert custody.record_start_requested(tmp_path, task_id=task, project_id='project', invocation_id=token,
            daemon_store_id=STORE, operation_id='op', slot_id='seat', surface='multi_model_review',
            source='review_substrate', request={'prompt': 'Read'})
        if token == 'refused':
            custody.emit(tmp_path, custody.START_FAILED, {'invocation_id': token, 'task_id': task, 'definite': True})
    if second != 'unknown_start':
        row = custody.RunCustody(task_id=task, run_id='run', invocation_id='sent', project_id='project',
            source='review_substrate', route_id='route', project_owned=True, ledger_root=str(tmp_path), **owner_facts())
        assert custody.record_started(tmp_path, row)
        absence = ClaudexorUnavailable('run_not_found', 'missing', status_code=404)
        absence.problem = {'context': {'storeId': 'foreign' if foreign else STORE}}
        with monkeypatch.context() as crash:  # The durable close survived; its immediate release did not.
            crash.setattr(custody, 'retire_project', lambda *a, **k: '')
            with pytest.raises(ClaudexorUnavailable, match='owning store') if foreign else nullcontext():
                custody.close_absent_run(tmp_path, gateway, row, 'missing', absence=absence)
        custody._CUSTODY.clear()
        saved = custody.replay(tmp_path)['run']
        assert saved.project_owned and bool(saved.closed_absent_store_id) is not foreign
    assert operation_record(tmp_path, 'op', 'seat')['state'] == 'failed_definite'
    if second != 'no_receipt':
        binding = {'task_id': task, 'slot_id': 'other' if second == 'other_seat' else 'seat',
                   'operation_id': 'op', 'pending_invocation_id': 'sent'}
        persist_call(tmp_path, task_id=task, call_id='op_error', call_type='test_review_error', payload={'error': 'lost'},
                     manifest={'review_operation_binding': binding, 'producer_complete': True})
    seat = {'operation_id': 'op', 'seat_id': 'seat', 'operation_state': 'in_flight'}
    retire_review_registrations(tmp_path, {'state': 'pending', 'rows': [seat]})
    assert gateway.removed == (['project'] if second == 'own_store' else [])


@pytest.mark.parametrize('task', ['api_skill_review', 'marketplace_install'])
def test_manual_stop_read_outlives_the_buyer_not_its_duty(tmp_path, task):
    from ouroboros import review_state

    gateway = Gateway()
    row = seed(tmp_path, task_id=task, source='review_substrate', invocation_id='seat')
    settle(tmp_path, gateway, row)
    assert not gateway.removed
    # The stop's run is settled, and the obligation writer has not yet pinned the roster.
    attempt = review_state.CommitAttemptRecord(ts='2026-01-02T03:04:05Z', commit_message='', status='blocked',
        task_id=task, paid=True, review_retry_key='wave', late_result_pending=True,
        triad_raw_results=[{'operation_id': 'op', 'operation_state': 'settled',
                            'usage': {'partial_output': {'retry': 'transient'}}}])
    state = review_state.AdvisoryReviewState(attempts=[attempt])
    review_state.save_state(tmp_path, state)
    retire_registrations(tmp_path, lambda: (set(), ()), gateway_factory=lambda: pytest.fail('attached while held'))
    attempt.late_result_pending = False
    review_state.save_state(tmp_path, state)
    sweep(tmp_path, gateway, set())
    assert not gateway.removed  # A cleared duty is not proof that an unread producer answer can be released.


@pytest.mark.parametrize('recorded_end', [False, True], ids=['run-clock', 'sooner-start-clock'])
def test_saved_stopped_review_holds_a_finite_original_continue_window(tmp_path, monkeypatch, recorded_end):
    from datetime import timedelta

    from ouroboros import deadline_utils
    from ouroboros.deadline_utils import parse_deadline_ts

    gateway = Gateway()
    recorded = deadline_utils.utc_now() + timedelta(seconds=60)
    row = _review_reader(tmp_path, gateway, 'owner', 'first', owns=True, max_seconds=120,
                         **({'generation_end_at': recorded.isoformat()} if recorded_end else {}))
    _save_review_reader(tmp_path, row, resumable=True)
    result(tmp_path, row.task_id)
    started = parse_deadline_ts(custody.replay(tmp_path)[row.run_id].started_ts)
    monkeypatch.setattr(deadline_utils, 'utc_now', lambda: started + timedelta(seconds=15))
    retire_registrations(tmp_path, lambda: (set(), ()), gateway_factory=lambda: gateway)
    assert not gateway.removed
    ended = recorded if recorded_end else started + timedelta(seconds=120)
    monkeypatch.setattr(deadline_utils, 'utc_now', lambda: ended + timedelta(seconds=1))
    retire_registrations(tmp_path, lambda: (set(), ()), gateway_factory=lambda: gateway)
    assert gateway.removed == ['project']


def test_bound_readonly_review_successor_ends_only_the_predecessors_continue_hold(tmp_path):
    from ouroboros.delegate_registration_policy import review_use

    gateway = Gateway()
    prior = _review_reader(tmp_path, gateway, 'owner', 'first', owns=True, max_seconds=120)
    _save_review_reader(tmp_path, prior, resumable=True)
    def first():
        return custody.replay(tmp_path)[prior.run_id]

    assert review_use(tmp_path, first()) == 'owed'
    assert custody.record_start_requested(tmp_path, task_id=prior.task_id, invocation_id='next',
        daemon_store_id=STORE, operation_id='next-op', slot_id='first', surface='result_review', source='review_substrate',
        continuation_of=prior.run_id, request={'prompt': 'Continue'})
    assert review_use(tmp_path, first()) == 'owed'  # A request alone can still be unsent/unknown.
    successor = custody.RunCustody(task_id=prior.task_id, run_id='next-run', invocation_id='next',
        daemon_store_id=STORE, source='review_substrate', continuation_of=prior.run_id, route_id='route', ledger_root=str(tmp_path))
    assert custody.record_started(tmp_path, successor, shape={'access': 'readonly', 'mode': 'ask'})
    assert custody.record_started(tmp_path, prior, shape={'access': 'readonly', 'mode': 'ask'})  # a STARTED replay may arrive after its successor
    assert first().review_successor == successor.run_id and review_use(tmp_path, first()) == ''
    assert not first().superseded_by and not first().patch_disposed


def _counting_full_reads(monkeypatch):
    """The project's sharers are ONE indexed store read per retire-eligible project and tick;
    the chain is never folded on the sweep."""
    from ouroboros import delegate_custody_current as current

    calls = []
    original = current.registration_observation

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(current, 'registration_observation', counted)
    monkeypatch.setattr(custody, '_iter_rows', lambda *a, **kw: pytest.fail('chain fold on the sweep'))
    return calls


def test_continuable_owned_project_never_pays_the_full_chain_read(tmp_path, monkeypatch):
    gateway = Gateway()
    row = seed(tmp_path)
    result(tmp_path, 'owner', status='failed', reason_code='worker_crash_signal')
    settle(tmp_path, gateway, row)
    # Terminal collection belongs to the body after readiness, not to the orphan sweep.
    delegate_collection.collect_terminal(tmp_path, 'run', gateway=gateway)
    calls = _counting_full_reads(monkeypatch)
    sweep(tmp_path, gateway, set())
    sweep(tmp_path, gateway, set())
    assert gateway.removed == [] and calls == []
    assert custody.replay(tmp_path)['run'].output_source, 'the body retained the terminal output'
    result(tmp_path, 'owner')  # Closing the Continue offer makes retirement eligible.
    sweep(tmp_path, gateway, set())
    assert gateway.removed == ['project'] and calls


def test_shared_project_kept_by_a_settled_sharer_reads_the_full_chain_once(tmp_path, monkeypatch):
    # The production sweep reads the held rows; a settled sharer that does not
    # own the registration is reached by one indexed read of the project's runs.
    from ouroboros import delegate_custody_current as current

    gateway = Gateway()
    owner = seed(tmp_path, task_id='a')
    sharer = custody.RunCustody(run_id='run-b', task_id='b', route_id='route', model='model',
                                project_id='project', project_owned=False, ledger_root=str(tmp_path))
    assert custody.record_started(tmp_path, sharer, shape={'access': 'readonly', 'mode': 'ask'})
    result(tmp_path, 'a')
    result(tmp_path, 'b', status='failed', reason_code='worker_crash_signal')
    settle(tmp_path, gateway, owner)
    settle(tmp_path, gateway, sharer)
    # Settlement retains an observation; the body (not the orphan sweep) finishes collection,
    # so the unowned sharer really is outside the held projection whose lookup this measures.
    for run_id in (owner.run_id, sharer.run_id):
        delegate_collection.collect_terminal(tmp_path, run_id, gateway=gateway)
    sweep(tmp_path, gateway, set())
    assert set(current.runs(tmp_path, 'state=?', ('held',))) == {owner.run_id}
    calls = _counting_full_reads(monkeypatch)
    sweep(tmp_path, gateway, set())
    first = len(calls)
    sweep(tmp_path, gateway, set())
    assert gateway.removed == []
    assert first == 1 and len(calls) == 2  # one indexed read per tick while the sharer keeps the project
    result(tmp_path, 'b')  # an ordinary finish closes the sharer's offer
    sweep(tmp_path, gateway, set())
    assert gateway.removed == ['project']


def test_a_registrations_gates_hold_out_a_continue_of_every_work_they_name(tmp_path):
    from ouroboros.delegate_registration_policy import registration_gates
    from ouroboros.owner_keep import claim_lock

    def free():
        out = []
        for task in ('user', 'line'):
            with claim_lock(tmp_path, task) as taken:
                out.append(taken)
        return out

    with registration_gates(tmp_path, {'user'}, {'line'}) as (reason, blocked, _close):
        assert (reason, blocked) == ('', '') and free() == [False, False]
    assert free() == [True, True]


@pytest.mark.parametrize('path', ['direct-before-gate', 'historical-direct-before-gate',
                                  'historical-child-root-before-gate'])
@pytest.mark.parametrize('press', [False, True], ids=['offer-only', 'admitted'])
def test_late_owner_continue_is_not_an_author_stop_offer(request, monkeypatch, path, press):
    """A real Continue is already queued, but has not published a START or used the engine."""
    from ouroboros import delegate_continuation, owner_keep, store
    from ouroboros.delegate_custody_current import run as custody_run
    from ouroboros.delegate_continuation import still_continuable
    from ouroboros.owner_continue import continuation_offer, recorded_continuation
    from ouroboros.owner_mailbox import KIND_OWNER_TEXT, write_owner_message
    from ouroboros.task_results import load_task_result, write_task_result
    from supervisor.continuation_admission import admit_continuation
    from tests._bound_registration import STORE
    from tests._budget_pause_exact_helpers import _install_queue
    from tests._owner_continue_helpers import NONCE, _running_predecessor
    from tests.test_continue_author_stop import STOP_AXES
    from tests.test_delegate_workspace_hold import X, _owed, _rows, _sweep, _walked

    historical = path.startswith('historical')
    env = request.getfixturevalue('w' if historical else 'x')
    if historical:
        folder, retire = _walked(env)
        env.root_x = str(folder)
        (folder / 'work.txt').write_text('kept', encoding='utf-8')
    else:
        def retire():
            return _sweep(env)
    queue, _, workers = _install_queue(env.root, monkeypatch)
    assert queue.owns_live_queue(env.root)

    owner, pred = ('t-a', 'parent-root') if path.startswith('historical-child') else ('t-a', 't-a')
    if path.startswith('historical-direct'):
        owner = pred = 'direct-root'  # a fresh owner, not the preseeded terminal test scaffold

    def author_stop(root, task):
        _running_predecessor(root, task)
        write_owner_message(root, 'Keep the old format too', task, msg_id='owner-2', kind=KIND_OWNER_TEXT)
        seed_result(root, task, {**load_task_result(root, task), 'status': 'completed',
                                 'reason_code': 'final_message', 'outcome_axes': STOP_AXES})

    if historical:
        row = custody_run(env.root, 'run-q')
    else:
        row = custody.RunCustody(run_id='run-owner', task_id=owner, project_id=X,
                                 daemon_store_id=STORE, settled=True, terminal_state='succeeded')
    if owner != pred or path.startswith(('direct', 'historical-direct')):
        row.task_id, row.root_task_id = owner, pred
        with store.open_store(env.root, write=True) as txn:
            txn.put_custody(row.run_id, vars(row), state='closed')
    author_stop(env.root, pred)
    assert continuation_offer(load_task_result(env.root, pred), pred)['eligible']
    assert not still_continuable(env.root, row, set()), 'an offer alone does not retain the registration'

    fired, admitted, reproved = [], [], []

    def late():
        if fired:
            return
        fired.append(True)
        if press:
            ack = admit_continuation(pred, action_nonce=NONCE)
            assert ack['ok'] and not ack['held'] and not ack['replay'], ack
            sid = ack['successor_task_id']
            admitted.append(sid)
            assert [pending['id'] for pending in workers.PENDING] == [sid]
            assert recorded_continuation(env.root, pred, sid)
            assert not _rows(env.root, custody.START_REQUESTED, sid) and not _rows(env.root, custody.STARTED, sid)

    with monkeypatch.context() as patch:
        if historical:
            def observe_authority(drive, entry, *args, **kwargs):
                verdict = still_continuable(drive, entry, *args, **kwargs)
                if admitted and entry.run_id == row.run_id:
                    reproved.append((verdict, store.bounded_wait(1) != 0))
                return verdict

            patch.setattr(delegate_continuation, 'still_continuable', observe_authority)
        gate = owner_keep.gate

        def before_gate(root, task_id, **kw):
            if task_id == pred:
                late()
            return gate(root, task_id, **kw)

        patch.setattr(owner_keep, 'gate', before_gate)
        first = retire()
    assert fired == [True], 'test reached the selected release boundary'
    if press:
        sid, = admitted
        assert not env.engine.deletes and env.engine.registered_root(X) == env.root_x, first
        if historical:
            assert first == ('held', 'continuable') and reproved == [(True, True)], (first, reproved)
        else:
            assert _owed(env.root) == [X]
        assert still_continuable(env.root, row, set()), 'the actual successor holds'
        workers.PENDING[:] = []  # finish the queued successor without starting a worker, run or model
        write_task_result(env.root, sid, 'completed', result='done', root_task_id=sid, reason_code='final_message')
        assert not still_continuable(env.root, row, set())
        retire()
    if not historical:
        retire()
        assert not _owed(env.root)
    assert env.engine.deletes == [X] and env.engine.registered_root(X) is None
    assert (Path(env.root_x) / 'work.txt').read_text(encoding='utf-8') == 'kept'
    assert not env.engine.run_posts


@pytest.mark.parametrize('consumer', ['helper', 'review_writable'])
def test_a_project_with_many_settled_adopters_leaves_other_starts_free(w, monkeypatch, consumer):  # noqa: F811
    """PERSIST: a real B START commits while A is between pages of its own settled bodies. No such body, task
    ownership read or Keep gate runs inside the route lock, including the final revalidation before release."""
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import contextmanager
    from threading import Event, local

    from ouroboros import delegate_custody_current as current, delegate_workspace_hold as hold
    from ouroboros import owner_keep, store, store_capture, task_store
    from supervisor.task_ownership import TaskOwnershipRead
    from tests._bound_registration import STORE, binding
    from tests._store_journal_shared import use_journal
    from tests.test_delegate_workspace_hold import X, _bound_real_lock_wait, _SlowEngine, _start_independent_r, _walked

    use_journal(monkeypatch, 'PERSIST')
    _bound_real_lock_wait(monkeypatch)
    monkeypatch.setenv('OUROBOROS_REVIEW_SESSION_ROUTE', 'some-route=weak-model:low')
    engine = w.use(_SlowEngine(slow=False))
    folder, _ = _walked(w)
    (w.root / 'Other').mkdir()
    artifact = folder / 'work.txt'
    artifact.write_text('kept', encoding='utf-8')
    adopters = [custody.RunCustody(run_id=f'adopter-{i:03}', task_id='t-b', project_id=X,
                    daemon_store_id=STORE, settled=True, project_resolution={**binding(root=str(folder)),
                    'registration_created': False}, request_event={'invocation_id': '', 'project_id': X,
                    'registration_workspace': '', 'long_result': 'x' * 32000}) for i in range(130)]
    with store.open_store(w.root, write=True) as txn:
        for row in adopters:
            txn.put_custody(row.run_id, vars(row), state='closed')
    assert not store.wal_file(store.store_path(w.root))
    from ouroboros import historical_retirement as hr, delegate_registration_policy as policy

    entered, resume, thread = Event(), Event(), local()
    pages, locked_work = [], []
    lock, decode, capture = hold.workspace_lock, current._decode, store_capture.capture
    load, gate, signatures = TaskOwnershipRead.load, owner_keep.gate, task_store.signatures

    @contextmanager
    def route_lock(*args, **kw):
        with lock(*args, **kw):
            thread.route = True
            try:
                yield
            finally:
                thread.route = False

    def in_locked_release():
        return getattr(thread, 'release', False) and getattr(thread, 'route', False)

    def watch_capture(conn, sql, params=(), columns=()):
        got = capture(conn, sql, params, columns)
        if getattr(thread, 'release', False) and tuple(columns) == ('run_id', 'facts'):
            members = [rid for rid, _raw in got.tuples() if rid.startswith('adopter-')]
            if members:
                pages.append(len(members))
                if in_locked_release():
                    locked_work.append('custody bodies')
        return got

    def watch_decode(raw):
        if getattr(thread, 'release', False) and str(raw.get('run_id')).startswith('adopter-'):
            if in_locked_release():
                locked_work.append('custody decode')
            if not entered.is_set():
                entered.set()
                assert resume.wait(30), 'the caller never released the suspended observation'
        return decode(raw)

    def watch_load(reader, task_id):
        if in_locked_release():
            locked_work.append('ownership body')
        return load(reader, task_id)

    def watch_gate(root, task_id, **kw):
        if in_locked_release():
            locked_work.append('Keep gate')
        return gate(root, task_id, **kw)

    def watch_signatures(root, ids):
        if in_locked_release():
            locked_work.append(('signatures', sorted(ids)))
        return signatures(root, ids)

    monkeypatch.setattr(hold, 'workspace_lock', route_lock)
    monkeypatch.setattr(store_capture, 'capture', watch_capture)
    monkeypatch.setattr(current, '_decode', watch_decode)
    monkeypatch.setattr(TaskOwnershipRead, 'load', watch_load)
    monkeypatch.setattr(owner_keep, 'gate', watch_gate)
    monkeypatch.setattr(task_store, 'signatures', watch_signatures)

    def retire():
        thread.release = True
        run = SimpleNamespace(root=w.root, census=lambda: {'t-c'}, live=lambda _id: False)
        return hr._attempt(run, hr._copy({}), engine, policy.engine_facts(engine),
                           {'id': X, 'root': str(folder)})

    with ThreadPoolExecutor(max_workers=1) as pool:
        retiring = pool.submit(retire)
        try:
            assert entered.wait(10), 'the walk did not read any of its direct adopter bodies'
            dispatched, outcome = _start_independent_r(w, consumer, 'own-page')
            assert dispatched and len(engine.run_posts) == 1 and not retiring.done(), outcome
            assert engine.registered_root(X) == str(folder), 'A still has custody'
        finally:
            resume.set()
        assert retiring.result(timeout=30)[0] == 'removed'
    assert len(pages) == 3 and max(pages) <= 64 and sum(pages) == len(adopters), pages
    assert locked_work == [('signatures', ['t-a', 't-b'])], locked_work
    assert engine.deletes == [X] and artifact.read_text(encoding='utf-8') == 'kept'
