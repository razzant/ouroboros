"""Remote start outcomes with in-memory records and inert stand-ins for all transport/effects."""
import time
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from ouroboros import model_wait, remote_deadline as deadline, remote_engines, remote_identity, remote_stops, remote_workspace, store
from ouroboros.gateways.claudexor import ClaudexorGateway, ClaudexorUnavailable


@pytest.mark.parametrize('case, definite', [
    ('local_stop', True), ('non_admission', True), ('generic_refusal', False),
    ('accepted_job', False), ('competing_mark', False), ('recovery', False), ('refusal_unrecorded', False),
])
def test_remote_start_keeps_permission_and_copy_unless_nonstart_is_proven(monkeypatch, case, definite):
    records, effects = {}, []
    ref = dict(_REF)
    gateway = object.__new__(remote_engines.RemoteEngineGateway)
    gateway.tunnel, gateway.engine_ref, gateway._store_identity = ref, ref, 'store'
    gateway.deadline_clock = deadline.ServerClock(offset=0, margin=5, grace=7)
    monkeypatch.setattr(store, 'open_store', lambda *a, **k: nullcontext(SimpleNamespace(get_row=lambda *a: None)))
    monkeypatch.setattr(deadline, '_held', lambda *a, **k: nullcontext())
    monkeypatch.setattr(deadline, '_load', lambda key, root=None: (
        ('ok', dict(records[key])) if key in records else ('absent', None)))
    def write(record, root=None):  # a sent refusal whose end cannot be saved must not read as closed
        if case == 'refusal_unrecorded' and record.get('state') == 'terminal':
            raise deadline.RecordUnwritten('unreadable')
        records.update({record['invocation_id']: dict(record)})

    monkeypatch.setattr(deadline, '_write', write)
    monkeypatch.setattr(deadline, 'settled_problem', lambda *_: ('', ''))
    monkeypatch.setattr(deadline, '_stopped', lambda *_: False)
    monkeypatch.setattr(remote_identity, 'installation_id', lambda: 'fixture-install')
    monkeypatch.setattr(model_wait, 'current_model_wait', lambda: None)
    monkeypatch.setattr(deadline, 'stop_wanted', lambda *_: case == 'local_stop')
    monkeypatch.setattr(remote_engines, 'admit_new_work', lambda *a, **k: effects.append('admit'))
    monkeypatch.setattr(gateway, '_record_phase', lambda _, phase: effects.append(phase))
    monkeypatch.setattr(gateway, '_prepare_start', lambda _request, _key, *, prepared_transfer=None: {
        '_staged_folder': {'created': True, 'folder': 'fixture'},
    })
    monkeypatch.setattr(remote_workspace, 'remove_unstarted_folder', lambda *_: effects.append('release') or ' released')

    def post(_self, _request, *, idempotency_key):
        assert idempotency_key == 'inv'
        effects.append('post')
        code, status = ('rate_limited', 429) if case == 'generic_refusal' else ('run_deadline_passed', 409)
        refusal = ClaudexorUnavailable(code, code, status_code=status)
        if case == 'accepted_job':
            refusal.problem = {'context': {'jobId': 'job', 'storeId': 'store', 'state': 'queued'}}
        raise refusal

    monkeypatch.setattr(ClaudexorGateway, 'start_run', post)
    if case == 'competing_mark':
        def other_posting_mark(*_):
            records['inv']['posted'] = 200
            raise deadline._unsent('remote_start_stopped', 'this call did not POST', posted=100)
        monkeypatch.setattr(deadline, 'note_posting', other_posting_mark)
    with pytest.raises(ClaudexorUnavailable) as caught:
        gateway.start_run({}, idempotency_key='inv', recovering=case == 'recovery')
    failure = caught.value
    assert deadline.start_proven_unrun(failure) is definite
    assert ('release' in effects) is definite
    assert ('post' in effects) is (case in {'non_admission', 'generic_refusal', 'accepted_job', 'refusal_unrecorded'})
    if case == 'recovery':
        assert failure.code == 'remote_start_not_replayed' and not effects and not records
        return
    assert (records['inv']['state'] == 'terminal') is definite
    if definite:
        assert records['inv']['ended'] == failure.code
        assert getattr(failure, 'unsent', False) is (case == 'local_stop')
    if case == 'accepted_job':
        assert records['inv']['accepted_job'] == 'job'
    if case == 'competing_mark':
        assert records['inv']['posted'] == 200
    if case == 'refusal_unrecorded':
        assert 'not confirmed saved' in str(failure) and getattr(failure, 'definite_refusal', False) is not True


@pytest.mark.parametrize('flag, recovering, written, closed, definite', [
    ('unsent', False, True, 'unsent', True), ('definite_refusal', False, True, 'sent', True),
    ('definite_refusal', False, False, 'sent', False), ('', False, True, '', False), ('unsent', True, True, '', False),
])
def test_ordinary_receipt_and_cleanup_consume_the_same_proof(monkeypatch, flag, recovering, written, closed, definite):
    from ouroboros import delegate_continuation
    from ouroboros.tools import delegate

    failure = ClaudexorUnavailable('fixture_refusal', 'fixture refusal')
    if flag:
        setattr(failure, flag, True)
    lookups, closures, retirements = [], [], []
    monkeypatch.setattr(delegate, '_start_lineage', lambda *a: None)
    monkeypatch.setattr(delegate, 'accepted_refused_start', lambda *a, **k: lookups.append(True))
    monkeypatch.setattr(delegate_continuation, 'settle_pre_admission_continuation_rejection', lambda *a, **k: None)
    monkeypatch.setattr(delegate, 'close_unsent_start', lambda *a: closures.append('unsent') or written)
    monkeypatch.setattr(delegate, 'close_sent_refusal', lambda *a: closures.append('sent') or written)
    monkeypatch.setattr(delegate.custody, 'custody_root', lambda ctx: 'fixture-drive')
    monkeypatch.setattr(delegate, '_retire_orphaned_registration', lambda *a, **k: retirements.append(
        (k['definite_refusal'], k['invocation_id'], k['history_facts'].get('start_sent', False))) or {})
    monkeypatch.setattr(delegate, '_fail', lambda *a, **k: k)
    result = delegate._settle_failed_start(
        SimpleNamespace(task_id='task', task_metadata={}), SimpleNamespace(stages_workspace=True), failure,
        recovering=recovering, start_attempted=True, requested=True, invocation_id='inv', owned_project_id='',
        project_persistent=False, history_facts=None, registration_resolution=None, snapshot_id='copy',
        drive='fixture-drive', inputs=SimpleNamespace(selected=[]))
    assert bool(lookups) is not bool(closed) and closures == ([closed] if closed else [])
    one_row = closed == 'sent' and definite  # its own START_FAILED landed: cleanup writes no second failure row
    assert retirements == [(definite, '' if one_row else 'inv', closed == 'sent')]
    assert result.get('definitely_unrun', False) is definite
    assert result.get('pending_invocation_id') == (None if definite else 'inv')


@pytest.mark.parametrize('remote_unrun, state, matches, capture', [
    (True, 'failed_definite', True, True), (False, 'failed_definite', True, False),
    (True, 'pending', True, False), (True, 'failed_definite', False, False),
])
def test_review_copy_needs_remote_proof_and_the_exact_durable_refusal(monkeypatch, remote_unrun, state, matches, capture):
    from ouroboros import delegate_custody, review_checking, review_session_custody

    allocation = {'allocated_by': 'inv'}
    checking = {'allocation': allocation, 'custody': {'execution_root': '/copy', 'target_root': '/source'}}
    record = dict(state=state, task_id='task', operation_id='op' if matches else 'other', run_id='',
                  request={'execution': {'workspaceRoot': '/copy'}, 'scope': {'root': '/source'}})
    monkeypatch.setattr(delegate_custody, 'invocation_record', lambda *_: record)
    monkeypatch.setattr(review_checking, 'terminal_seat_evidence', lambda *a, **k: k)
    result = review_session_custody.failed_start_seat_evidence(
        'fixture-drive', 'task', 'op', RuntimeError('fixture'), checking, 'inv',
        unrequested=False, posted=True, remote_unrun=remote_unrun)
    assert result['unsent'] is (allocation if capture else None)


_REF = dict(kind='remote', connection='fixture', ssh_host='fixture', engine_home='/fixture', store='store',
            principal='SHA256:fixture-host-key/1000')
_REQUEST = {'invocation_id': 'inv', 'task_id': 'task'}


class _Txn:
    """An in-memory stand-in of the custody store's rows: ``get_row`` by (set, key) and the bound-runs index."""

    def __init__(self, rows, bound=None):
        self.rows, self.bound = rows, dict(bound or {})

    def get_row(self, name, key):
        return self.rows.get((name, key))

    def custody_rows(self, *_args):
        return dict(self.bound)


def _requested_rows(phase=None):
    from ouroboros.delegate_invocation import INVOCATIONS

    return {(INVOCATIONS, 'inv'): {'state': 'pending', 'run_id': '', 'request': dict(_REQUEST)},
            ('custody_open', 'invocation:inv'): {'request': dict(_REQUEST), **({'remote_start_phase': phase} if phase else {})}}


def _custody_store(monkeypatch, rows, emitted, on_staging=None):
    """The custody write as the store performs it here: its staging guard, then the two reductions these races touch."""
    from ouroboros import delegate_custody
    from ouroboros.delegate_invocation import INVOCATIONS
    from ouroboros.delegate_pending import open_facts, remote_phase_admits

    txn = _Txn(rows)
    monkeypatch.setattr(store, 'open_store', lambda *a, **k: nullcontext(txn))
    monkeypatch.setattr(store, 'probe', lambda *a, **k: ('present', None))

    def emit(_root, kind, payload):
        event, key = {**payload, 'type': kind}, ('custody_open', 'invocation:inv')
        if not remote_phase_admits(txn, event):
            return False
        emitted.append(event)
        if kind == delegate_custody.REMOTE_START_PHASE and key in rows:
            rows[key] = open_facts(rows[key], event)
        elif kind == delegate_custody.START_FAILED and event.get('definite') is True:
            rows.pop(key, None)
            rows[(INVOCATIONS, 'inv')] = {**rows[(INVOCATIONS, 'inv')], 'state': 'failed_definite'}
        if kind == delegate_custody.REMOTE_START_PHASE and event['phase'] == 'staging' and on_staging:
            on_staging()
        return True

    monkeypatch.setattr(delegate_custody, 'emit', emit)


def _fresh_gateway(monkeypatch, records, effects):
    ref = dict(_REF)
    gateway = object.__new__(remote_engines.RemoteEngineGateway)
    gateway.tunnel, gateway.engine_ref, gateway._store_identity = ref, ref, 'store'
    gateway.custody_root = 'fixture-drive'
    gateway.deadline_clock = deadline.ServerClock(offset=0, margin=5, grace=7)
    monkeypatch.setattr(deadline, '_held', lambda *a, **k: nullcontext())
    monkeypatch.setattr(deadline, '_load', lambda key, root=None: (
        ('ok', dict(records[key])) if key in records else ('absent', None)))
    monkeypatch.setattr(deadline, '_write', lambda row, root=None: records.update({row['invocation_id']: dict(row)}))
    monkeypatch.setattr(deadline, 'settled_problem', lambda *_: ('', ''))
    monkeypatch.setattr(deadline, '_stopped', lambda *_: False)
    monkeypatch.setattr(deadline, 'stop_wanted', lambda *_: False)
    monkeypatch.setattr(remote_identity, 'installation_id', lambda: 'fixture-install')
    monkeypatch.setattr(model_wait, 'current_model_wait', lambda: None)
    monkeypatch.setattr(remote_engines, 'admit_new_work', lambda *a, **k: effects.append('admit'))
    monkeypatch.setattr(gateway, '_prepare_start', lambda _request, _key, *, prepared_transfer=None: {
        '_staged_folder': {'created': True, 'folder': 'fixture'},
    })
    monkeypatch.setattr(remote_workspace, 'remove_unstarted_folder', lambda *_: effects.append('release') or ' released')

    def post(_self, _request, *, idempotency_key):
        assert idempotency_key == 'inv'
        effects.append('post')
        return {'runId': 'run', 'deadline': {}}

    monkeypatch.setattr(ClaudexorGateway, 'start_run', post)
    return gateway


@pytest.mark.parametrize('case, closed', [
    ('exact', True), ('other_store', False), ('other_mark', False), ('bound_job', False), ('unwritten', False),
])
def test_sent_refusal_ends_only_the_permission_this_post_marked(monkeypatch, case, closed):
    at = '2026-11-26T00:00:00Z'
    records = {'inv': dict(invocation_id='inv', run_id='', engine_ref=dict(_REF), state='unconfirmed', posted=100.0,
                           requested_at=at, connection='fixture', **({'accepted_job': 'job'} if case == 'bound_job' else {}))}

    def held(*_a, **_k):
        if case == 'unwritten':
            raise deadline.RecordUnwritten('contention')
        return nullcontext()

    monkeypatch.setattr(deadline, '_held', held)
    monkeypatch.setattr(deadline, '_load', lambda key, root=None: ('ok', dict(records[key])))
    monkeypatch.setattr(deadline, '_write', lambda row, root=None: records.update({row['invocation_id']: dict(row)}))
    refusal = ClaudexorUnavailable('run_deadline_passed', 'run_deadline_passed', status_code=409)
    assert deadline.start_refusal(
        'inv', refusal, store='store', at='2026-11-26T00:00:01Z' if case == 'other_mark' else at,
        engine_ref=dict(_REF, store='other') if case == 'other_store' else dict(_REF)) is closed
    assert deadline.start_proven_unrun(refusal) is closed
    assert (records['inv']['state'] == 'terminal') is closed
    assert ('not confirmed saved' in str(refusal)) is not closed


@pytest.mark.parametrize('case, sends', [
    ('staging', True), ('posting', False), ('other_request', False), ('ended', False), ('other_store', False),
    ('posted', False), ('decided', False),
])
def test_retry_sends_only_a_staging_proven_unposted_here(monkeypatch, case, sends):
    from ouroboros.delegate_invocation import INVOCATIONS

    rows = _requested_rows('posting' if case == 'posting' else 'staging')
    if case == 'decided':
        rows[(INVOCATIONS, 'inv')]['resume_decisions'] = {'other': {}}
    if case == 'other_request':
        rows[('custody_open', 'invocation:inv')]['request'] = dict(_REQUEST, task_id='other')
    record = dict(invocation_id='inv', run_id='', state='terminal' if case == 'ended' else 'unconfirmed',
                  engine_ref=dict(_REF, store='other') if case == 'other_store' else dict(_REF),
                  **({'posted': 1.0} if case == 'posted' else {}))
    monkeypatch.setattr(deadline, '_load', lambda *_a, **_k: ('ok', dict(record)))
    monkeypatch.setattr(store, 'open_store', lambda *a, **k: nullcontext(_Txn(rows)))
    gateway = SimpleNamespace(custody_root='fixture-drive', engine_ref=dict(_REF))
    if sends:
        assert deadline.check_start(gateway, 'inv', recovering=True) is True
        return
    with pytest.raises(ClaudexorUnavailable) as caught:
        deadline.check_start(gateway, 'inv', recovering=True)
    assert caught.value.code == 'remote_start_not_replayed'


@pytest.mark.parametrize('case, admitted', [
    ('posting_open_staging', True), ('posting_after_sweep', False), ('posting_after_posting', False),
    ('posting_direct_call', True), ('posting_after_resume', False), ('posting_contained', False),
    ('sweep_open_staging', True), ('sweep_after_posting', False), ('sweep_bound_run', False), ('sweep_unread', False),
    ('settings_no_send', True), ('posting_raw_pending_unopened', False), ('posting_indexed_then_erased', False),
])
def test_one_end_of_a_remote_staging_wins_in_its_write(case, admitted):
    from ouroboros import delegate_custody
    from ouroboros.delegate_invocation import INVOCATIONS
    from ouroboros.delegate_pending import remote_phase_admits

    rows = _requested_rows('posting' if case in ('posting_after_posting', 'sweep_after_posting') else 'staging')
    opened, record = rows[('custody_open', 'invocation:inv')], rows[(INVOCATIONS, 'inv')]
    if case == 'posting_after_resume':
        record['resume_decisions'] = {'other': {}}
    if case == 'posting_contained':
        opened['containment_fault'] = {'reason': 'panic_remote_stop_unconfirmed'}
    if case == 'posting_after_sweep':
        rows.pop(('custody_open', 'invocation:inv'))
        record['state'] = 'failed_definite'
    if case in ('posting_direct_call', 'sweep_unread', 'posting_indexed_then_erased'):
        rows.clear()
    if case == 'posting_raw_pending_unopened':  # a raw pending row without its open one is no direct call
        rows.pop(('custody_open', 'invocation:inv'))
    txn = _Txn(rows, {'run': {'invocation_id': 'inv'}} if case == 'sweep_bound_run' else None)
    if case.startswith('posting'):
        event = {'type': delegate_custody.REMOTE_START_PHASE, 'invocation_id': 'inv', 'phase': 'posting',
                 **({'expected_phase': 'staging'} if case == 'posting_indexed_then_erased' else {})}
    else:
        event = {'type': delegate_custody.START_FAILED, 'invocation_id': 'inv', 'definite': True,
                 **({} if case == 'settings_no_send' else {'expected_phase': 'staging'})}
    assert remote_phase_admits(txn, event) is admitted


def test_a_sweep_that_closed_staging_first_leaves_the_post_lookup_only(monkeypatch):
    from ouroboros import delegate_custody

    records, effects, emitted, closed = {}, [], [], []
    gateway = _fresh_gateway(monkeypatch, records, effects)
    rows = _requested_rows()
    _custody_store(monkeypatch, rows, emitted, on_staging=lambda: closed.append(remote_stops.resolve_unsent_start(
        'fixture-drive', {**_REQUEST, 'remote_start_phase': 'staging', 'engine_ref': {}})))
    with pytest.raises(ClaudexorUnavailable) as caught:
        gateway.start_run({}, idempotency_key='inv')
    failure = caught.value
    assert [result['action'] for result in closed] == ['invocation_closed_unsent']
    assert failure.code == 'remote_start_not_replayed' and getattr(failure, 'unsent', None) is not True
    assert not deadline.start_proven_unrun(failure)
    assert 'post' not in effects and 'release' not in effects
    assert records['inv']['state'] == 'unconfirmed'  # the loser closes no permission of the winner's closure
    assert [event['type'] for event in emitted].count(delegate_custody.START_FAILED) == 1


def test_recovered_remote_start_rechecks_pending_input_authority_after_staging(monkeypatch):
    from ouroboros.delegate_pending import RETRY_INPUTS_UNVERIFIED
    from ouroboros.delegate_resume import StartHeld

    records, effects, emitted = {}, [], []
    gateway = _fresh_gateway(monkeypatch, records, effects)
    _custody_store(monkeypatch, _requested_rows(), emitted,
                   on_staging=lambda: effects.append('staging'))
    # The recovered invocation in the delegate tool has already proved its current inputs.
    # Here we model the source being withdrawn during remote preparation.
    monkeypatch.setattr(deadline, 'check_start', lambda *args, **kwargs: True)

    def current_at_post():
        assert 'staging' in effects
        raise StartHeld(RETRY_INPUTS_UNVERIFIED)

    with pytest.raises(StartHeld, match=RETRY_INPUTS_UNVERIFIED):
        gateway.start_run({}, idempotency_key='inv', recovering=True, before_post=current_at_post)
    assert 'post' not in effects and 'release' not in effects
    assert records['inv']['state'] == 'unconfirmed'
    assert not any(event.get('phase') == 'posting' for event in emitted)


def test_fresh_remote_start_withdrawn_after_staging_retires_its_copy_and_permission(monkeypatch):
    """Gateway level (the low-level eligibility fixtures, not the fresh row's unproven-store gate): a fresh start whose
    linked inputs fail the check after staging is a local no-send that closes exactly like any other."""
    from ouroboros import delegate_custody, delegate_pending
    from ouroboros.delegate_resume import StartHeld

    records, effects, emitted = {}, [], []
    gateway = _fresh_gateway(monkeypatch, records, effects)
    _custody_store(monkeypatch, _requested_rows(), emitted, on_staging=lambda: effects.append('staging'))

    def withdrawn(*_args):
        assert 'staging' in effects
        raise StartHeld(delegate_pending.RETRY_INPUTS_UNVERIFIED)

    monkeypatch.setattr(delegate_pending, 'check_replay_inputs', withdrawn)
    with pytest.raises(ClaudexorUnavailable) as caught:
        gateway.start_run({}, idempotency_key='inv', before_post=lambda: delegate_pending.withdrawn_before_post(None, {}))
    failure = caught.value
    assert failure.code == 'linked_inputs_withdrawn' and failure.unsent is True and deadline.start_proven_unrun(failure)
    assert not deadline.start_proven_unrun(failure, recovering=True)  # a retry's earlier unknown is never closed by it
    assert 'post' not in effects and 'release' in effects and records['inv']['state'] == 'terminal'
    assert not any(event.get('phase') == 'posting' for event in emitted)
    assert [event['type'] for event in emitted].count(delegate_custody.START_FAILED) == 0  # the caller's settlement closes it


def test_a_post_that_recorded_posting_first_keeps_a_stale_sweep_from_closing_it(monkeypatch):
    from ouroboros import delegate_custody
    from ouroboros.delegate_invocation import INVOCATIONS

    records, effects, emitted = {}, [], []
    gateway = _fresh_gateway(monkeypatch, records, effects)
    rows = _requested_rows()
    _custody_store(monkeypatch, rows, emitted)
    assert gateway.start_run({}, idempotency_key='inv')['runId'] == 'run' and effects.count('post') == 1
    result = remote_stops.resolve_unsent_start('fixture-drive', {**_REQUEST, 'remote_start_phase': 'staging', 'engine_ref': {}})
    assert result['action'] == 'invocation_retained'
    assert rows[(INVOCATIONS, 'inv')]['state'] == 'pending'
    assert not any(event['type'] in (delegate_custody.START_FAILED, delegate_custody.RECONCILED) for event in emitted)
    assert records['inv']['run_id'] == 'run'


def test_recovering_sends_proven_unposted_staging_once_under_its_first_bound(monkeypatch):
    records, effects, emitted = {}, [], []
    gateway = _fresh_gateway(monkeypatch, records, effects)
    bound = time.time() + 3600
    records['inv'] = dict(invocation_id='inv', run_id='', connection='fixture', engine_ref=dict(_REF), state='unconfirmed',
                          bound_at=bound, period_sec=deadline.PERIOD_SEC, policy=deadline.POLICY_STOP, finish_until=None,
                          created=1.0)
    _custody_store(monkeypatch, _requested_rows('staging'), emitted)
    assert gateway.start_run({}, idempotency_key='inv', recovering=True)['runId'] == 'run'
    assert effects.count('post') == 1 and records['inv']['run_id'] == 'run'
    assert records['inv']['bound_at'] == bound
    assert deadline._epoch(records['inv']['requested_at']) <= bound - 12 + 1


@pytest.mark.parametrize('committed', [True, False])
def test_settings_proven_no_send_closes_without_an_old_phase_read(monkeypatch, committed):
    from ouroboros import delegate_custody

    emitted = []
    monkeypatch.setattr(delegate_custody, 'emit', lambda root, kind, event: emitted.append((kind, event)) or committed)
    result = remote_stops.resolve_unsent_start('fixture-drive', {'invocation_id': 'inv', 'task_id': 'inv', 'engine_ref': {}},
                                               basis='its start was refused before its POST left', expected_phase=None)
    assert result['action'] == ('invocation_closed_unsent' if committed else 'invocation_retained')
    assert emitted[0][0] == delegate_custody.START_FAILED and 'expected_phase' not in emitted[0][1]
    assert [kind for kind, _ in emitted[1:]] == ([delegate_custody.RECONCILED] if committed else [])


@pytest.mark.parametrize('held, committed', [(False, True), (False, False), (True, True)])
def test_a_sent_refusal_closes_as_sent_only_under_its_own_admission(monkeypatch, held, committed):
    from contextlib import contextmanager

    from ouroboros import delegate_custody, delegate_resume

    emitted = []

    @contextmanager
    def admit(root, member, iid):
        assert (root, member, iid) == ('fixture-drive', 'task', 'inv')
        if held:
            raise delegate_resume.StartHeld('delegated_start_custody_changed')
        yield

    monkeypatch.setattr(delegate_resume, '_admit_start', admit)
    monkeypatch.setattr(delegate_custody, 'emit', lambda root, kind, event: emitted.append((kind, event)) or committed)
    assert delegate_resume.close_sent_refusal(
        'fixture-drive', 'task', 'inv', 'run_deadline_passed', {'access': 'readonly'}) is (committed and not held)
    assert emitted == ([] if held else [(delegate_custody.START_FAILED, {
        'access': 'readonly', 'run_id': '', 'project_id': '', 'reason': 'run_deadline_passed', 'definite': True,
        'start_sent': True, 'project_retired': False, 'invocation_id': 'inv', 'task_id': 'task'})])


@pytest.mark.parametrize('remote_unrun, closure, raises, released', [
    (True, 'own', False, True), (True, 'sweep', False, False), (True, 'pending', False, False),
    (True, 'own', True, False), (False, 'pending', False, True),
])
def test_review_token_goes_only_with_its_own_recorded_fate(monkeypatch, remote_unrun, closure, raises, released):
    from ouroboros import delegate_custody, review_session_custody

    calls, state = [], {'pending_invocation_id': 'inv', 'service_gap': 'scratch_unavailable'}
    facts = dict(reason='run_deadline_passed', task_id='task', surface='review', slot_id='seat', start_sent=True)
    own = {'type': delegate_custody.START_FAILED, 'definite': True, 'run_id': '', 'invocation_id': 'inv', **facts}
    failure = {'own': own, 'pending': None, 'sweep': {**own, 'reason': 'remote_start_not_sent', 'surface': '',
                                                       'slot_id': '', 'start_sent': False}}[closure]

    def retire(**given):
        calls.append(given)
        if raises:
            raise RuntimeError('fixture cleanup failure')

    custody = SimpleNamespace(START_FAILED=delegate_custody.START_FAILED, invocation_record=lambda drive, iid: {
        'state': 'pending' if failure is None else 'failed_definite', 'run_id': ''})
    monkeypatch.setattr(store, 'open_store', lambda *a, **k: nullcontext(_Txn(
        {} if failure is None else {('custody_refused', 'inv'): {'failure': failure}})))
    assert review_session_custody.settle_unbound_review_start(
        custody, 'fixture-drive', state, 'inv', definite=True, remote_unrun=remote_unrun, retire=retire, **facts) is released
    assert calls == [{'definite_refusal': True, 'invocation_id': 'inv', **facts}]
    assert ('pending_invocation_id' in state, 'service_gap' in state) == (not released, not released)


def test_a_review_seat_sent_refusal_says_it_was_sent():
    from ouroboros import delegate_custody, review_execution

    emitted = []
    custody = SimpleNamespace(START_FAILED=delegate_custody.START_FAILED,
                              emit=lambda drive, kind, event: emitted.append((kind, event)) or True)
    review_execution._retire_orphaned_review_registration(
        custody, None, 'fixture-drive', '', definite_refusal=True, reason='run_deadline_passed', invocation_id='inv',
        start_sent=True)
    assert [(kind, event['definite'], event['start_sent']) for kind, event in emitted] == [
        (delegate_custody.START_FAILED, True, True)]


def test_a_fresh_start_no_request_indexed_still_posts_as_a_direct_call(monkeypatch):
    records, effects, emitted = {}, [], []
    gateway = _fresh_gateway(monkeypatch, records, effects)
    _custody_store(monkeypatch, {}, emitted)
    assert gateway.start_run({}, idempotency_key='inv')['runId'] == 'run' and effects.count('post') == 1
    assert [event.get('expected_phase') for event in emitted if event.get('phase') == 'posting'] == [None]


def test_a_recovering_start_whose_indexed_row_vanished_before_posting_stays_lookup_only(monkeypatch):
    records, effects, emitted = {}, [], []
    gateway = _fresh_gateway(monkeypatch, records, effects)
    records['inv'] = dict(invocation_id='inv', run_id='', connection='fixture', engine_ref=dict(_REF), state='unconfirmed',
                          bound_at=time.time() + 3600, period_sec=deadline.PERIOD_SEC, policy=deadline.POLICY_STOP,
                          finish_until=None, created=1.0)
    rows = _requested_rows('staging')
    _custody_store(monkeypatch, rows, emitted, on_staging=rows.clear)  # proven at check_start, erased before posting
    with pytest.raises(ClaudexorUnavailable) as caught:
        gateway.start_run({}, idempotency_key='inv', recovering=True)
    assert caught.value.code == 'remote_start_not_replayed' and getattr(caught.value, 'unsent', None) is not True
    assert 'post' not in effects and 'release' not in effects
    assert 'posted' not in records['inv'] and records['inv']['state'] == 'unconfirmed'
