"""Remote start outcomes with in-memory records and inert stand-ins for all transport/effects."""
import json
import time
from contextlib import contextmanager, nullcontext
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
        def other_posting_mark(*_, **_kw):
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


@pytest.mark.parametrize('staged, flag, recovering, written, closed, definite', [
    (True, 'unsent', False, True, 'unsent', True), (True, 'definite_refusal', False, True, 'sent', True),
    (True, 'definite_refusal', False, False, 'sent', False), (True, '', False, True, '', False),
    (True, 'unsent', True, True, '', False),
    # A local engine's own no-send counts like a remote one's; its refusal of a sent start does not.
    (False, 'unsent', False, True, 'unsent', True), (False, 'unsent', False, False, 'unsent', False),
    (False, 'unsent', True, True, '', False), (False, 'definite_refusal', False, True, '', False),
])
def test_ordinary_receipt_and_cleanup_consume_the_same_proof(
        monkeypatch, staged, flag, recovering, written, closed, definite):
    from ouroboros import delegate_continuation
    from ouroboros.tools import delegate

    failure = ClaudexorUnavailable('fixture_refusal', 'fixture refusal')
    if flag:
        setattr(failure, flag, True)
    if flag == 'unsent' and not staged:
        failure.unsent_proof = {'transport': 'ConnectTimeout'}  # the local engine's client always names its cause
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
        SimpleNamespace(task_id='task', task_metadata={}), SimpleNamespace(stages_workspace=staged), failure,
        recovering=recovering, start_attempted=True, requested=True, invocation_id='inv', owned_project_id='',
        project_persistent=False, history_facts=None, registration_resolution=None, snapshot_id='copy',
        drive='fixture-drive', inputs=SimpleNamespace(selected=[]))
    assert bool(lookups) is (not staged or not closed), 'a local start first reads what custody already bound'
    assert closures == ([closed] if closed else [])
    one_row = definite and (closed == 'sent' or not staged)  # its own START_FAILED landed: cleanup writes no second one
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


def _recording_gateway(monkeypatch, records):
    ref = dict(_REF)
    gateway = object.__new__(remote_engines.RemoteEngineGateway)
    gateway.tunnel, gateway.engine_ref, gateway._store_identity = ref, ref, 'store'
    gateway.custody_root = 'fixture-drive'
    gateway.deadline_clock = deadline.ServerClock(offset=0, margin=5, grace=7)
    monkeypatch.setattr(deadline, '_held', lambda *a, **k: nullcontext())
    monkeypatch.setattr(deadline, '_load', lambda key, root=None: (
        ('ok', dict(records[key])) if key in records else ('absent', None)))

    def write(row, root=None, *, admitted=None):
        if admitted is not None and not admitted():
            return False
        records[row['invocation_id']] = dict(row)
        return True

    monkeypatch.setattr(deadline, '_write', write)
    monkeypatch.setattr(deadline, 'settled_problem', lambda *_: ('', ''))
    monkeypatch.setattr(deadline, '_stopped', lambda *_: False)
    monkeypatch.setattr(deadline, 'stop_wanted', lambda *_: False)
    monkeypatch.setattr(remote_identity, 'installation_id', lambda: 'fixture-install')
    monkeypatch.setattr(model_wait, 'current_model_wait', lambda: None)
    return gateway


def _fresh_gateway(monkeypatch, records, effects):
    gateway = _recording_gateway(monkeypatch, records)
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


def _saved_engine_settings(monkeypatch, gateway):
    from ouroboros import remote_session_policy

    ref = gateway.engine_ref
    row = {'name': ref['connection'], 'ssh_host': ref['ssh_host'], 'engine_home': ref['engine_home'], 'trusted': True}
    settings = {remote_engines.ENGINE_CONNECTIONS_KEY: [row],
                remote_engines.TRUST_KEY: {row['name']: {'store': ref['store'], 'principal': ref['principal']}}}
    monkeypatch.setattr(remote_session_policy, 'live_session_settings', lambda: (settings, None))
    monkeypatch.setattr(remote_session_policy, '_live_session_document', lambda: None)
    return row


@pytest.mark.parametrize('case', ['before_transfer', 'removed', 'removal_unknown', 'existing_copy', 'direct_workspace',
                                  'transfer_unconfirmed'])
def test_remote_start_refusal_receipt_distinguishes_run_send_and_transfer(monkeypatch, case):
    from ouroboros import delegate_continuation, engine_facts
    from ouroboros.tools import delegate

    records, effects = {}, []
    gateway = _recording_gateway(monkeypatch, records)
    row = _saved_engine_settings(monkeypatch, gateway)
    monkeypatch.setattr(store, 'open_store', lambda *a, **k: nullcontext(_Txn({})))
    monkeypatch.setattr(gateway, '_record_phase', lambda _, phase: effects.append(phase))
    monkeypatch.setattr(gateway, 'serves', lambda *_: False)
    monkeypatch.setattr(gateway, '_request', lambda *_a, **_k: pytest.fail('must not contact the control API'))
    if case == 'before_transfer':
        row['enabled'] = False

    def transfer():
        effects.append('transfer')
        if case == 'transfer_unconfirmed':
            raise ClaudexorUnavailable('remote_staging_unconfirmed', 'The remote host did not confirm the staged copy.')
        row['enabled'] = False
        if case == 'direct_workspace':
            return {'prompt': 'no uploaded inputs'}
        return {'prompt': 'p', '_staged_folder': {'created': case != 'existing_copy', 'folder': '/fixture/inv'}}

    def cleanup(*_a, **_k):
        effects.append('cleanup')
        if case == 'removal_unknown':
            raise ClaudexorUnavailable('remote_ssh_timeout', 'disconnected before cleanup answered')

    monkeypatch.setattr(remote_engines, 'run_ssh', cleanup)
    with pytest.raises(ClaudexorUnavailable) as exc:
        gateway.start_run({}, idempotency_key='inv', prepared_transfer=transfer)
    failure = exc.value
    code = 'remote_staging_unconfirmed' if case == 'transfer_unconfirmed' else 'remote_engine_disabled'
    assert failure.unsent is True and failure.code == code
    assert effects == ([] if case == 'before_transfer' else ['staging', 'transfer'] + (
        ['posting'] if case != 'transfer_unconfirmed' else []) + (
        ['cleanup'] if case in {'removed', 'removal_unknown'} else []))
    if case == 'before_transfer':
        assert not records
    else:
        assert records['inv']['state'] == 'terminal' and records['inv']['ended'] == code
        assert not records['inv'].get('posted')

    monkeypatch.setattr(delegate_continuation, 'settle_pre_admission_continuation_rejection', lambda *a, **k: None)
    monkeypatch.setattr(delegate, 'close_unsent_start', lambda *a: True)
    monkeypatch.setattr(delegate, '_retire_orphaned_registration', lambda *a, **k: {})
    monkeypatch.setattr(delegate.custody, 'custody_root', lambda _: 'fixture-drive')
    monkeypatch.setattr(engine_facts, 'engine_pool_line', lambda: '')
    result = delegate._settle_failed_start(
        SimpleNamespace(task_id='task', task_metadata={}), gateway, failure, recovering=False, start_attempted=True,
        requested=True, invocation_id='inv', owned_project_id='', project_persistent=False, history_facts=None,
        registration_resolution=None, snapshot_id='')
    receipt = json.loads(result.text)
    assert receipt['reason'] == code and receipt['definitely_unrun'] is True and 'pending_invocation_id' not in receipt
    detail = receipt['detail']
    assert ('nothing was sent' in detail.lower()) is (case == 'before_transfer')
    assert ('This call did not send a run-creation request.' in detail) is (case != 'before_transfer')
    assert ('had already been staged' in detail) is (case in {'removed', 'removal_unknown', 'existing_copy'})
    assert ('did not confirm the staged copy' in detail) is (case == 'transfer_unconfirmed')
    assert ('was removed again' in detail) is (case == 'removed')
    assert ('Removal of the staged copy at /fixture/inv could not be confirmed.' in detail) is (case == 'removal_unknown')


@pytest.mark.parametrize('change, period', [
    ('shorten', 3600), ('lengthen', 7200), ('withdraw-trust', None), ('replace-store', None), ('unreadable', None),
    ('launch-only', 900), ('drop-disk-keep-launch', 900), ('test-session-consent', 900),
])
def test_legacy_posting_checks_live_trust_and_period_together(tmp_path, monkeypatch, change, period):
    from ouroboros import config, remote_session_policy, settings_integrity

    records, effects, emitted, reads = {}, [], [], []
    gateway = _recording_gateway(monkeypatch, records)
    monkeypatch.setattr(gateway, 'serves', lambda *_: False)
    _custody_store(monkeypatch, _requested_rows(), emitted)
    path = tmp_path / 'settings.json'
    monkeypatch.setattr(config, 'SETTINGS_PATH', path)
    subject = {key: _REF[key] for key in ('ssh_host', 'engine_home', 'store', 'principal')}
    row = {'name': 'fixture', **{key: subject[key] for key in ('ssh_host', 'engine_home')}, 'trusted': True}
    choice = {'period_sec': 7200, 'subject': subject}
    connections, trust = remote_engines.ENGINE_CONNECTIONS_KEY, remote_engines.TRUST_KEY
    trust_text = json.dumps({'fixture': {key: subject[key] for key in ('store', 'principal')}})
    monkeypatch.delenv(connections, raising=False)
    monkeypatch.delenv(trust, raising=False)
    if change in ('launch-only', 'drop-disk-keep-launch'):
        monkeypatch.setenv(trust, trust_text)
    period_key = remote_session_policy.SILENT_PERIODS_KEY
    settings = {connections: [row], period_key: json.dumps({'fixture': choice})}
    if change != 'launch-only':
        settings[trust] = trust_text  # a saved trust map is JSON text, as in a Settings write
    path.write_text(config.serialize_settings(settings), encoding='utf-8')
    if change == 'test-session-consent':
        gateway.consent = (subject['store'], subject['principal'])

    load, phase = settings_integrity.read_settings_json_strict, gateway._record_phase

    def read_settings(source, *, behind_writer=False, **kwargs):
        if source == path and behind_writer and 'transfer' in effects:
            reads.append(tuple(effects))  # count the entry read, not its torn-write recovery behind the lock
        return load(source, behind_writer=behind_writer, **kwargs)

    def record_phase(key, name, **expected):
        phase(key, name, **expected)
        effects.append(name)
        if name != 'posting':
            return
        assert records['inv']['period_sec'] == (900 if change == 'launch-only' else 7200)
        assert not records['inv'].get('posted')
        if change in ('shorten', 'lengthen'):
            seconds = 3600 if change == 'shorten' else 14400
            settings[period_key] = json.dumps({'fixture': {**choice, 'period_sec': seconds}})
        if change in ('withdraw-trust', 'drop-disk-keep-launch', 'test-session-consent'):
            settings.pop(trust)
        if change == 'replace-store':
            settings[trust] = json.dumps({'fixture': {'store': 'other-store', 'principal': subject['principal']}})
        path.write_text('{' if change == 'unreadable' else config.serialize_settings(settings), encoding='utf-8')

    def post(method, path, *, json_body, **_):
        assert (method, path) == ('POST', '/v2/runs')
        effects.append('post')
        record = records['inv']
        assert record['period_sec'] == period and json_body['deadline']['at'] == record['requested_at']
        assert record['requested_local'] - record['posted'] == pytest.approx(period)
        return {'runId': 'run', 'deadline': {**json_body['deadline'], 'revision': 0, 'state': 'armed'}}

    def transfer():
        effects.append('transfer')
        return {'prompt': 'p', '_staged_folder': {'created': True, 'folder': '/fixture/inv'}}

    monkeypatch.setattr(settings_integrity, 'read_settings_json_strict', read_settings)
    monkeypatch.setattr(gateway, '_record_phase', record_phase)
    monkeypatch.setattr(gateway, '_request', post)
    monkeypatch.setattr(remote_workspace, 'remove_unstarted_folder', lambda *_: effects.append('release') or '')
    if period is None:
        with pytest.raises(ClaudexorUnavailable) as exc:
            gateway.start_run({}, idempotency_key='inv', prepared_transfer=transfer)
        failure = exc.value
        assert failure.code == {'withdraw-trust': 'remote_engine_untrusted',
                                'replace-store': 'remote_engine_identity_changed',
                                'unreadable': 'remote_engine_settings_unreadable'}[change]
        assert failure.unsent is True and deadline.start_proven_unrun(failure)
        assert not records['inv'].get('posted') and records['inv']['state'] == 'terminal'
    else:
        assert gateway.start_run({}, idempotency_key='inv', prepared_transfer=transfer)['runId'] == 'run'
        assert records['inv']['state'] == 'confirmed'
    assert reads == [('staging', 'transfer', 'posting')]  # no second strict read after transfer
    assert effects == ['staging', 'transfer', 'posting', 'release' if period is None else 'post']


@pytest.mark.parametrize('change', ['before_issue', 'after_issue', 'expired_before_create', 'after_create_attempt',
                                    'expired_after_create_attempt', 'paused_after_create_attempt', 'never'])
def test_claim_admission_reports_the_dispatch_and_staging_it_observed(tmp_path, monkeypatch, change):
    from ouroboros import delegate_custody as custody, delegate_invocation as inv, engine_facts, owner_pause, review_operation
    from ouroboros.delegate_resume import checked_start
    from ouroboros.gateways.claudexor import DaemonEndpoint
    from ouroboros.gateways.claudexor_metadata import descriptor_stamp
    from ouroboros.owner_pause import run_operation

    records, effects = {}, []
    gateway = _recording_gateway(monkeypatch, records)
    gateway.custody_root = tmp_path
    # The fixture already has a post-handshake ref and store. A gateway exposes that store only while its
    # descriptor generation is current, even with this test's inert transport.
    descriptor = tmp_path / 'control-api.json'
    descriptor.write_text('{"generation": 1}', encoding='utf-8')
    gateway._endpoint = DaemonEndpoint('127.0.0.1', 1, 'fixture-token', str(descriptor), descriptor_stamp(descriptor))
    assert gateway.store_identity == 'store'
    row = _saved_engine_settings(monkeypatch, gateway)
    now = [time.time()]
    monkeypatch.setattr(remote_engines, 'time', SimpleNamespace(time=lambda: now[0]))
    sender = {'pid': 101, 'birth': 'fixture'}
    monkeypatch.setattr(review_operation, 'controller_identity', lambda: sender)
    monkeypatch.setattr(gateway, 'serves', lambda *_: False)
    monkeypatch.setattr(remote_engines, 'run_ssh', lambda *_a, **_k: pytest.fail('no cleanup on the claim path'))

    assert custody.emit(tmp_path, custody.START_REQUESTED, {**_REQUEST, 'run_id': '', 'root_task_id': 'task',
        'request': {'prompt': 'p'}, 'engine_ref': gateway.engine_ref, 'daemon_store_id': 'store',
        inv.MODE: True, inv.CLAIM_SENDER: sender})

    def transfer():
        effects.append('transfer')
        return {'prompt': 'p', '_staged_folder': {'created': True, 'folder': '/fixture/inv'}, '_sent': {'files': 2}}

    def posting(_body):
        if change == 'before_issue':
            row['trusted'] = False

    claim_id, digest = 'sc-' + 'a' * 32, 'sha256:' + 'b' * 64
    issued_bodies = []

    def request(method, path, *, json_body, headers, expect_status):
        assert method == 'POST' and headers['Idempotency-Key'] == 'inv'
        assert json_body['prompt'] == 'p' and '_staged_folder' not in json_body and '_sent' not in json_body
        if path == '/v2/start-claims/runs':
            assert expect_status == 200
            issued_bodies.append(dict(json_body))
            effects.append('issue')
            if change == 'after_issue':
                row['trusted'] = False
            if change == 'expired_before_create':
                now[0] = deadline._epoch(json_body['deadline']['at']) + 1
            return {'claimId': claim_id, 'storeId': 'store', 'operation': 'run.create', 'threadId': None,
                    'requestDigest': digest, 'state': 'open', 'issuedAt': '2026-12-21T07:00:00Z'}
        assert path == f'/v2/start-claims/{claim_id}/runs'
        assert expect_status == (200, 202) and headers['X-Claudexor-Store-Identity'] == '1'
        assert issued_bodies == [json_body], 'create uses the exact body that received the one claim'
        effects.append('create')
        if change.endswith('after_create_attempt'):
            if change == 'after_create_attempt':
                row['trusted'] = False
            if change == 'expired_after_create_attempt':
                now[0] = deadline._epoch(json_body['deadline']['at']) + 1
            raise ClaudexorUnavailable('daemon_unreachable', 'create response did not arrive')
        return {'runId': 'run', 'jobId': 'job', 'storeId': 'store', 'deadline': {**json_body['deadline'],
                'state': 'armed', 'revision': 0}, 'runDir': '/fixture/run'}

    monkeypatch.setattr(gateway, '_request', request)
    if change == 'paused_after_create_attempt':
        admitted = owner_pause.admitted_again

        def pause_before_settle(**kwargs):
            if 'create' in effects:
                raise owner_pause.OwnerPauseRefused('owner_pause', held=True)
            return admitted(**kwargs)

        monkeypatch.setattr(owner_pause, 'admitted_again', pause_before_settle)

    def start():
        source = SimpleNamespace(drive_root=tmp_path, task_id='task', root_task_id='task')
        return run_operation(source, checked_start(tmp_path, 'task', 'inv', lambda: gateway.start_run(
            {}, idempotency_key='inv', prepared_transfer=transfer, posting=posting), first=True, claimed=True))

    if change == 'never':
        handle = start()
        assert effects == ['transfer', 'issue', 'create']
        assert handle['runId'] == 'run' and handle['storeId'] == 'store'
        assert handle['remoteRunDir'] == '/fixture/run' and 'runDir' not in handle
        assert records['inv']['run_id'] == 'run' and records['inv']['state'] == 'confirmed'
        return

    with pytest.raises(ClaudexorUnavailable) as exc:
        start()
    failure = exc.value
    attempted = change.endswith('after_create_attempt')
    expected_code = ('daemon_unreachable' if attempted else 'remote_start_stopped' if change == 'expired_before_create'
                     else 'remote_engine_untrusted')
    assert failure.code == expected_code and failure.engine_claim == 'unknown'
    assert effects == ['transfer'] + ([] if change == 'before_issue' else ['issue']) + (['create'] if attempted else [])
    assert 'nothing was sent' not in str(failure).lower() and 'had already been staged' in str(failure)
    assert ('This call did not send a run-creation request.' in str(failure)) is not attempted
    assert ('its outcome is unconfirmed' in str(failure)) is attempted
    assert 'was removed' not in str(failure)
    assert records['inv']['posted'] and records['inv']['state'] == 'unconfirmed'
    saved = custody.invocation_record(tmp_path, 'inv')
    assert saved['state'] == 'pending' and saved[inv.CLAIM_RETURNED] is True and not saved['run_id']
    assert saved[inv.CLAIM] == (None if change == 'before_issue' else {
        'claim_id': claim_id, 'store_id': 'store', 'operation': 'run.create', 'thread_id': None, 'request_digest': digest,
    })
    if attempted:
        from ouroboros.tools import delegate

        assert failure.claim_create_error.code == 'daemon_unreachable' and not deadline.start_proven_unrun(failure)
        later = failure.__cause__
        if change == 'paused_after_create_attempt':
            assert isinstance(later, owner_pause.OwnerPauseRefused) and later.held
        else:
            assert later.code == ('remote_start_stopped' if change == 'expired_after_create_attempt' else 'remote_engine_untrusted')
        monkeypatch.setattr(delegate.custody, 'custody_root', lambda _: tmp_path)
        monkeypatch.setattr(engine_facts, 'engine_pool_line', lambda: '')
        result = delegate._settle_failed_start(
            SimpleNamespace(task_id='task', task_metadata={}), gateway, failure, recovering=False, start_attempted=True,
            requested=True, invocation_id='inv', owned_project_id='', project_persistent=False, history_facts=None,
            registration_resolution=None, snapshot_id='', drive=tmp_path, request_body={'prompt': 'p'},
            authority=SimpleNamespace(investigation=False), inputs=SimpleNamespace(lineage=None, selected=[]))
        receipt = json.loads(result.text)
        assert receipt['reason'] == 'daemon_unreachable' and receipt['pending_invocation_id'] == 'inv'
        assert not receipt.get('definitely_unrun') and 'its outcome is unconfirmed' in receipt['detail']
        assert all(claim not in result.text.lower() for claim in ('nothing was sent', 'did not send', 'not created', 'nothing ran'))
        assert custody.invocation_record(tmp_path, 'inv')['state'] == 'pending' and effects == ['transfer', 'issue', 'create']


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


@pytest.mark.parametrize('race', ['none', 'posting', 'filled'])
def test_claimed_input_withdrawal_closes_only_proven_staging(tmp_path, monkeypatch, race):
    from ouroboros import delegate_custody as custody, delegate_invocation as inv, remote_retirement as retirement
    from ouroboros.gateways.claudexor_start_claims import RUN, routing

    records, effects = {}, []
    gateway = _fresh_gateway(monkeypatch, records, effects)
    gateway.custody_root = tmp_path
    gateway.engine_ref = {**_REF, 'remote_root': '/copies'}
    assert custody.emit(tmp_path, custody.START_REQUESTED, {
        **_REQUEST, 'run_id': '', 'root_task_id': 'task', 'request': {'prompt': 'p'},
        'engine_ref': gateway.engine_ref, 'daemon_store_id': 'store', inv.MODE: True,
    })

    def withdraw():
        if race == 'posting':
            gateway._record_phase('inv', 'posting', expected_phase='staging')
        if race == 'filled':
            assert custody.emit(tmp_path, custody.ENGINE_CLAIM, {**_REQUEST, 'run_id': '', inv.CLAIM: {
                'claim_id': 'sc-' + 'a' * 32, 'store_id': 'store', 'operation': RUN, 'thread_id': None,
                'request_digest': 'sha256:' + 'b' * 64,
            }})
        raise ClaudexorUnavailable('linked_inputs_withdrawn', 'the selected source was withdrawn')

    with routing('inv', lambda *_a, **_k: pytest.fail('claim issue must not send')):
        with pytest.raises(ClaudexorUnavailable, match='source was withdrawn') as exc:
            gateway.start_run({}, idempotency_key='inv', before_post=withdraw)
    assert exc.value.engine_claim == ('unsent' if race == 'none' else 'unknown')
    assert records['inv']['state'] == 'unconfirmed' and effects == ['admit']
    with store.open_store(tmp_path, write=False) as txn:
        duty = txn.get_row(retirement.RUNLESS_DUTIES, 'inv')
        refusal = txn.get_row('custody_refused', 'inv')
        if race == 'none':
            assert duty['staged'] is True and refusal['failure']['reason'] == 'linked_inputs_withdrawn'
            assert refusal['failure']['event_id'] == duty['closure_event_id']
        else:
            assert duty is None and refusal is None


def test_claimed_panic_staging_can_close_offline_but_cannot_create_or_clean_now(tmp_path, monkeypatch):
    from ouroboros import delegate_custody as custody, delegate_invocation as inv, owner_keep, remote_retirement as retirement
    from ouroboros import review_operation
    from ouroboros.gateways.claudexor_start_claims import routing

    records, effects, removals = {}, [], []
    gateway = _fresh_gateway(monkeypatch, records, effects)
    ref = {**_REF, 'remote_root': '/copies'}
    gateway.custody_root, gateway.engine_ref = tmp_path, ref
    sender = {'pid': 101, 'birth': 'fixture'}
    monkeypatch.setattr(review_operation, 'controller_identity', lambda: sender)
    monkeypatch.setattr(review_operation, 'controller_state', lambda *_a: 'alive')
    monkeypatch.setattr(owner_keep, 'gate', lambda *_a: nullcontext(''))
    monkeypatch.setattr(retirement, 'retire_staged', lambda ref, key, *, runless, admitted:
                        removals.append((ref, key, runless, admitted())) or True)
    assert custody.emit(tmp_path, custody.START_REQUESTED, {
        **_REQUEST, 'run_id': '', 'root_task_id': 'task', 'request': {'prompt': 'p'},
        'engine_ref': ref, 'daemon_store_id': 'store', inv.MODE: True, inv.CLAIM_SENDER: sender,
    })

    def stop_during_stage(*_args, prepared_transfer=None):
        assert prepared_transfer is None
        assert custody.emit(tmp_path, custody.CONTAINMENT_FAULT, {**_REQUEST, 'run_id': '',
            'reason': remote_stops.PANIC_STOP_UNCONFIRMED, 'detail': 'stop requested', 'engine_ref': ref})
        [closed] = custody.reconcile_orphaned_runs(tmp_path, set(), attach_remote=False,
            gateway_factory=lambda: pytest.fail('staging Stop must not contact an engine'))
        assert closed['action'] == 'invocation_closed_unsent'
        assert retirement.retire_runless(tmp_path, lambda: True) == [] and not removals  # still in the staging call
        return {'_staged_folder': {'created': True, 'folder': 'fixture'}}

    monkeypatch.setattr(gateway, '_prepare_start', stop_during_stage)
    with routing('inv', lambda *_a, **_k: pytest.fail('claim issue must not send')):
        with pytest.raises(ClaudexorUnavailable) as exc:
            gateway.start_run({}, idempotency_key='inv')
    # Readmit after the transfer returns, but custody already closed staging so no claim is issued.
    assert exc.value.code == 'remote_start_not_replayed' and effects == ['admit', 'admit'] and not removals
    with store.open_store(tmp_path, write=False) as txn:
        duty = txn.get_row(retirement.RUNLESS_DUTIES, 'inv')
        assert duty['staged'] is True and duty['sender_returned'] is True
        assert txn.get_row('custody_refused', 'inv')['failure']['reason'] == 'remote_start_not_sent'
    stopped = False
    eligible = retirement._runless_current

    def stop_after_proof(*args):
        nonlocal stopped
        proof = eligible(*args)
        assert proof is not None
        stopped = True
        return proof

    def sweep():
        return custody.reconcile_orphaned_runs(tmp_path, set(),
            gateway_factory=lambda: pytest.fail('runless retirement does not need an engine gateway'),
            observe_pending=lambda: not stopped, replay_pending=lambda: not stopped,
            attach_remote=lambda: not stopped)

    with monkeypatch.context() as stop:
        stop.setattr(retirement, '_runless_current', stop_after_proof)
        assert sweep() == [] and stopped
    assert records['inv']['state'] == 'unconfirmed' and not removals
    with store.open_store(tmp_path, write=False) as txn:
        assert txn.get_row(retirement.RUNLESS_DUTIES, 'inv') == duty
    stopped = False
    [removed] = sweep()
    assert removed['action'] == retirement.RUNLESS_RETIRED and removals == [(ref, 'inv', True, True)]


@pytest.mark.parametrize('proof', ['returned', 'dead', 'unknown', 'filled', 'damaged'])
def test_posting_stop_closes_only_an_empty_exact_slot_after_the_checked_sender_is_over(tmp_path, monkeypatch, proof):
    from ouroboros import delegate_custody as custody, delegate_invocation as inv
    from ouroboros import execution_domain, owner_keep, review_operation
    from ouroboros import remote_retirement as retirement
    from ouroboros.delegate_resume import StartHeld, checked_start
    from ouroboros.gateways.claudexor_start_claims import RUN, routed
    from ouroboros.owner_pause import run_operation

    records, effects, removals = {}, [], []
    gateway = _fresh_gateway(monkeypatch, records, effects)
    ref = {**_REF, 'remote_root': '/copies'}
    gateway.custody_root, gateway.engine_ref = tmp_path, ref
    sender = {'pid': 101, 'birth': 'fixture'}
    monkeypatch.setattr(review_operation, 'controller_identity', lambda: sender)
    monkeypatch.setattr(review_operation, 'controller_state', lambda _: 'alive')
    monkeypatch.setattr(remote_stops, '_LOOKED_UP', {})
    monkeypatch.setattr(retirement, '_RETIRE_DUE', {})
    monkeypatch.setattr(owner_keep, 'gate', lambda *_a: nullcontext(''))
    monkeypatch.setattr(retirement, 'retire_staged', lambda ref, key, *, runless, admitted:
                        removals.append((ref, key, runless, admitted())) or True)

    def offline():
        raise ClaudexorUnavailable('remote_unreachable', 'no tunnel in this fixture')

    monkeypatch.setattr(execution_domain, 'engine_factory', lambda *_a, **_kw: offline)
    monkeypatch.setattr(ClaudexorGateway, 'start_run', lambda client, request, *, idempotency_key:
                       routed(idempotency_key)(client, RUN, None, request))
    monkeypatch.setattr(gateway, '_request', lambda *_a, **_kw: pytest.fail('must not issue or create'))
    assert custody.emit(tmp_path, custody.START_REQUESTED, {
        **_REQUEST, 'run_id': '', 'root_task_id': 'task', 'request': {'prompt': 'p'},
        'engine_ref': ref, 'daemon_store_id': 'store', inv.MODE: True, inv.CLAIM_SENDER: sender,
    })

    def sweep():
        return custody.reconcile_orphaned_runs(tmp_path, set(), attach_remote=False, gateway_factory=offline)

    phase = gateway._record_phase

    def stop_at_posting(key, name, **expected):
        phase(key, name, **expected)
        effects.append(name)
        if name != 'posting':
            return
        if proof == 'filled':
            assert custody.emit(tmp_path, custody.ENGINE_CLAIM, {**_REQUEST, inv.CLAIM: {
                'claim_id': 'sc-' + 'a' * 32, 'store_id': 'store', 'operation': RUN, 'thread_id': None,
                'request_digest': 'sha256:' + 'b' * 64}, inv.CLAIM_SENDER: sender})
        assert custody.emit(tmp_path, custody.CONTAINMENT_FAULT, {**_REQUEST, 'run_id': '',
            'reason': remote_stops.PANIC_STOP_UNCONFIRMED, 'engine_ref': ref})
        sweep()
        assert custody.invocation_record(tmp_path, key)['state'] == 'pending'  # sender is still inside the lease

    monkeypatch.setattr(gateway, '_record_phase', stop_at_posting)
    real_emit = custody.emit
    with monkeypatch.context() as fault:
        if proof in {'dead', 'unknown'}:
            fault.setattr(custody, 'emit', lambda root, kind, payload, **kw: (
                kind != custody.ENGINE_CLAIM_RETURNED and real_emit(root, kind, payload, **kw)))
        with pytest.raises(StartHeld, match='delegated_start_custody_changed'):
            run_operation(SimpleNamespace(drive_root=tmp_path, task_id='task', root_task_id='task'),
                          checked_start(tmp_path, 'task', 'inv', lambda: gateway.start_run({}, idempotency_key='inv'),
                                        first=True, claimed=True))
    # Local recipient reads before staging, before saving posting, and inside the claim callback.
    # Custody still blocks issue/create (the transport sentinel above); no cleanup ran.
    assert effects == ['admit', 'staging', 'admit', 'posting', 'admit'] and not removals
    assert records['inv']['state'] == 'unconfirmed'
    before = custody.invocation_record(tmp_path, 'inv')
    assert before.get(inv.CLAIM_RETURNED, False) is (proof in {'returned', 'damaged'})
    if proof in {'dead', 'unknown'}:
        monkeypatch.setattr(review_operation, 'controller_state', lambda _: proof)
    if proof == 'damaged':
        with store.open_store(tmp_path, write=True) as txn:
            opened = txn.get_row('custody_open', 'invocation:inv')
            opened.pop(inv.CLAIM)
            txn.put_row('custody_open', 'invocation:inv', opened)
    outcomes = sweep()
    closed = proof in {'returned', 'dead'}
    assert any(row['action'] == 'invocation_closed_unsent' for row in outcomes) is closed
    assert custody.invocation_record(tmp_path, 'inv')['state'] == ('failed_definite' if closed else 'pending')
    assert records['inv']['state'] == 'unconfirmed' and not removals
    with store.open_store(tmp_path, write=False) as txn:
        duty = txn.get_row(retirement.RUNLESS_DUTIES, 'inv')
        refused = txn.get_row('custody_refused', 'inv')
        assert bool(duty) is closed
        if closed:
            refusal = refused['failure']
            assert duty['staged'] and refusal['expected_phase'] == 'posting' and refusal['stop_intent_id']
            assert refusal[inv.CLAIM_SENDER] == sender and duty['closure_event_id'] == refusal['event_id']
            assert inv.CLAIM_RETURNED not in refusal  # the sweep never manufactures a sender's return
        else:
            assert refused is None
    retired = retirement.retire_runless(tmp_path, lambda: True)
    assert [row['action'] for row in retired] == ([retirement.RUNLESS_RETIRED] if closed else [])
    assert records['inv']['state'] == ('terminal' if closed else 'unconfirmed')
    assert retirement.retire_runless(tmp_path, lambda: True) == []
    assert removals == ([(ref, 'inv', True, True)] if closed else [])


def _panic_before_staging(root, monkeypatch, *, reserved=False, claimed=True, with_sender=True):
    """Publish the original invocation, then record Panic's debt before the remote gateway starts preparing it."""
    from ouroboros import delegate_custody as custody, delegate_invocation as inv
    from ouroboros import review_operation
    from ouroboros.task_results import write_task_result

    sender, ref = {'pid': 101, 'birth': 'fixture'}, {**_REF, 'remote_root': '/copies'}
    monkeypatch.setattr(review_operation, 'controller_state', lambda identity: 'dead' if identity == sender else 'unknown')
    monkeypatch.setattr(deadline, 'mark_owed', lambda *_: None)
    monkeypatch.setattr(remote_stops, '_LOOKED_UP', {})
    write_task_result(root, 'task', 'running', root_task_id='task')
    assert custody.record_start_requested(root, **_REQUEST, run_id='', root_task_id='task', request={'prompt': 'p'},
        engine_ref=ref, daemon_store_id='store', idempotency_key=custody.idempotency_key('probe'),
        **({inv.MODE: True} if claimed else {}), **({inv.CLAIM_SENDER: sender} if with_sender else {}),
        **({'source': 'review_substrate:seat', 'handoff': inv.HANDOFF_UNSENT} if reserved else {}))
    [before] = custody.pending_invocations(root)
    assert 'remote_start_phase' not in before and not remote_stops.owed(before)
    stop = remote_stops.record_owed_stops(root, runs=[])
    assert stop == {'runs': 0, 'starts': 1}
    [owed] = custody.pending_invocations(root)
    assert remote_stops.owed(owed)
    return before, owed, sender


@pytest.mark.parametrize('case', ['offline', 'online', 'alive', 'unknown', 'legacy', 'no-sender', 'damaged',
                                 'bad-phase', 'filled', 'foreign-store', 'changed-stop', 'changed-phase', 'lookup-only'])
def test_panic_owed_remote_start_before_staging_closes_without_asking_engine(tmp_path, monkeypatch, case):
    from ouroboros import delegate_custody as custody, delegate_invocation as inv, delegate_resume, execution_domain, owner_keep
    from ouroboros import remote_retirement as retirement, review_operation

    before, owed, sender = _panic_before_staging(tmp_path, monkeypatch, claimed=case != 'legacy',
                                                 with_sender=case != 'no-sender')
    monkeypatch.setattr(retirement, '_RETIRE_DUE', {})
    opened, raced = [], []

    def engine():
        opened.append(True)
        if case == 'online':
            return SimpleNamespace(handshake=lambda: None, close=lambda: None, store_identity='store',
                                   engine_ref=before['engine_ref'])
        raise ClaudexorUnavailable('remote_unreachable', 'test transport is offline')

    monkeypatch.setattr(execution_domain, 'engine_factory', lambda *_a, **_k: engine)
    if case in {'alive', 'unknown'}:
        monkeypatch.setattr(review_operation, 'controller_state', lambda _: case)
    if case in {'damaged', 'bad-phase'}:
        with store.open_store(tmp_path, write=True) as txn:
            row = txn.get_row('custody_open', 'invocation:inv')
            if case == 'damaged':
                del row[inv.CLAIM]
            else:
                row['remote_start_phase'] = None  # no writer encodes absence as an explicit phase
            txn.put_row('custody_open', 'invocation:inv', row)
    if case == 'filled':
        # A recorded claim stands even if the phase record is missing. No group miss can erase it.
        with store.open_store(tmp_path, write=True) as txn:
            raw = txn.get_row(inv.INVOCATIONS, 'inv')
            opened_row = txn.get_row('custody_open', 'invocation:inv')
            claim = {'claim_id': 'sc-' + 'a' * 32, 'store_id': 'store', 'operation': 'run.create',
                     'thread_id': None, 'request_digest': 'sha256:' + 'b' * 64}
            txn.put_row(inv.INVOCATIONS, 'inv', {**raw, inv.CLAIM: claim})
            txn.put_row('custody_open', 'invocation:inv', {**opened_row, inv.CLAIM: claim})
    if case == 'foreign-store':
        # The sweep enumerated a stale/foreign engine address for the same local id.
        read = custody.pending_invocations
        monkeypatch.setattr(custody, 'pending_invocations', lambda *a, **k: [
            {**row, 'engine_ref': {**row['engine_ref'], 'store': 'foreign'}} for row in read(*a, **k)])
    if case in {'changed-stop', 'changed-phase', 'lookup-only'}:
        emit = custody.emit

        def race(root, kind, payload, **kwargs):
            if kind == custody.START_FAILED and payload.get('stop_intent_id'):
                raced.append(kind)
                if case == 'changed-stop':
                    remote_stops.record_owed_stops(root, runs=[], starts=[before])  # another recorder's earlier read
                elif case == 'changed-phase':
                    assert emit(root, custody.REMOTE_START_PHASE, {**_REQUEST, 'phase': 'staging'})
                else:
                    start = delegate_resume.address(before)
                    assert delegate_resume._record(root, start, 'task', {'actor': 'owner'}, 'keep the unknown')
            return emit(root, kind, payload, **kwargs)

        monkeypatch.setattr(custody, 'emit', race)

    outcomes = custody.reconcile_orphaned_runs(tmp_path, set(), attach_remote=False, gateway_factory=engine)
    with store.open_store(tmp_path, write=False) as txn:
        closed = txn.get_row('custody_refused', 'inv')
        duty = txn.get_row(retirement.RUNLESS_DUTIES, 'inv')
    if case not in {'offline', 'online'}:
        assert custody.invocation_record(tmp_path, 'inv')['state'] == 'pending'
        assert closed is None and duty is None and remote_stops.owed_stop_counts(tmp_path)['fixture']['starts'] == 1
        if case in {'changed-stop', 'changed-phase', 'lookup-only'}:
            assert raced == [custody.START_FAILED]
        return

    assert len(outcomes) == 1 and outcomes[0]['action'] == 'invocation_closed_unsent' and not opened
    assert custody.invocation_record(tmp_path, 'inv')['state'] == 'failed_definite'
    assert not remote_stops.owed_stop_counts(tmp_path)
    failure = closed['failure']
    assert failure['stop_intent_id'] == owed['containment_fault']['event_id']
    assert failure['request_event_id'] == closed['request']['event_id']
    assert failure['expected_phase'] is None and failure[inv.CLAIM_SENDER] == sender
    assert not failure.get('start_sent') and inv.CLAIM_RETURNED not in failure and 'remote_folder' not in failure
    assert duty == {'closure_event_id': failure['event_id'], 'staged': False}
    monkeypatch.setattr(owner_keep, 'gate', lambda *_: nullcontext(''))
    monkeypatch.setattr(deadline, '_held', lambda: nullcontext())
    monkeypatch.setattr(deadline, '_load', lambda _: ('absent', None))
    monkeypatch.setattr(retirement, 'retire_staged', lambda *_a, **_k: pytest.fail('nothing was staged'))
    [retired] = retirement.retire_runless(tmp_path, lambda: True)
    assert retired['action'] == retirement.RUNLESS_RETIRED
    assert not custody.reconcile_orphaned_runs(tmp_path, set(), attach_remote=False, gateway_factory=engine)


@pytest.mark.parametrize('edge', ['permission-read', 'write-reread', 'marker-read', 'unstaged', 'sealed-turn',
                                  'ssh-binding-read', 'ssh-completed', 'restart-permission-read',
                                  'panic-permission-read', 'restart-attach-lock'])
def test_runless_retirement_rechecks_stop_before_each_new_effect(tmp_path, monkeypatch, edge):
    from ouroboros import config, delegate_custody as custody, delegate_invocation as inv, owned_shutdown, platform_layer
    from ouroboros import remote_retirement as retirement, server_control, server_maintenance as maintenance
    from ouroboros import claudexor_daemon
    from ouroboros.gateways import claudexor_start_claims as wire
    from supervisor import queue

    monkeypatch.setattr(config, 'DATA_DIR', tmp_path)
    monkeypatch.setattr(remote_identity, 'installation_id', lambda: 'fixture-install')
    monkeypatch.setattr(retirement, '_RETIRE_DUE', {})
    key, ref = 'inv', {**_REF, 'remote_root': '/copies'}
    fails_if_opened = lambda: pytest.fail('runless retirement must not open an engine gateway')  # noqa: E731
    if edge == 'unstaged':
        _panic_before_staging(tmp_path, monkeypatch)
        [closed] = custody.reconcile_orphaned_runs(tmp_path, set(), attach_remote=False, gateway_factory=fails_if_opened)
        assert closed['action'] == 'invocation_closed_unsent'
    else:
        sealed = edge == 'sealed-turn'
        payload = {**_REQUEST, 'run_id': ''}
        claim = {'claim_id': 'sc-' + 'b' * 32, 'store_id': ref['store'], 'request_digest': 'sha256:' + 'a' * 64,
                 'operation': wire.TURN if sealed else wire.RUN, 'thread_id': 'thread-1' if sealed else None}
        at = '2026-12-14T00:00:00Z'
        receipt = {**claim, 'status': 'turn_sealed' if sealed else 'refused', 'decided_at': at}
        if sealed:
            receipt.update(turn_id='turn-1', sealed_at=at)
        assert custody.emit(tmp_path, custody.START_REQUESTED, {**payload, inv.MODE: True, 'engine_ref': ref,
            'daemon_store_id': ref['store'], 'request': {'prompt': 'p'}, 'root_task_id': 'task'})
        for phase in ('staging', 'posting'):
            assert custody.emit(tmp_path, custody.REMOTE_START_PHASE, {**payload, 'phase': phase, 'connection': 'fixture'})
        assert custody.emit(tmp_path, custody.ENGINE_CLAIM, {**payload, inv.CLAIM: claim})
        assert custody.emit(tmp_path, custody.START_FAILED, {**payload, 'definite': True, inv.RECEIPT: receipt})
        with deadline._held():
            deadline._write({**payload, 'state': 'terminal' if edge == 'marker-read' else 'unconfirmed',
                             'engine_ref': ref, 'installation_id': 'fixture-install'})

    marker = deadline._marker(None, key)
    if edge == 'marker-read':  # the previous terminal write landed but marker removal did not
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()
    with store.open_store(tmp_path, write=False) as txn:
        duty = txn.get_row(retirement.RUNLESS_DUTIES, key)
    assert duty['staged'] is (edge != 'unstaged')
    stopped, removals, reads = False, [], 0
    bindings, tunnel_effects = [], []
    host = {'connection': 'fixture', 'ssh_host': 'fixture', 'remote_root': '/copies', 'control_path': ''}
    held, load = deadline._held, deadline._load
    generation_edge = edge.startswith(('restart-', 'panic-'))

    @contextmanager
    def held_until_stop(*args, **kwargs):
        nonlocal stopped
        with held(*args, **kwargs):
            yield
        if edge in {'unstaged', 'sealed-turn'}:
            stopped = True  # permission check completed; no SSH is needed

    def load_until_stop(iid, root=None):
        nonlocal stopped, reads
        if iid != key:
            return load(iid, root)
        reads += 1
        if edge == 'write-reread' and reads == 2:
            deadline._mark(root, key, 'owed')  # a lockless stop intent arrived after the first read
        evidence = load(iid, root)
        if reads == {'permission-read': 1, 'marker-read': 1, 'write-reread': 2,
                     'restart-permission-read': 1, 'panic-permission-read': 1}.get(edge):
            stopped = True
            if edge == 'restart-permission-read':
                monkeypatch.setattr(owned_shutdown._GENERATION_STOP, 'deadline', 1.0)
            if edge == 'panic-permission-read':
                monkeypatch.setattr(server_control, '_restart_stop_requested', True)
        return evidence

    def bound_host(given, **_kwargs):
        nonlocal stopped
        assert given == ref
        if edge == 'ssh-binding-read' and not bindings:
            stopped = True  # sweep closed during proof, before the SSH child admission door
        bindings.append(given)
        return host

    def remove(given, script, **kwargs):
        nonlocal stopped
        assert given == host and '/.incoming-*' in script
        assert script.endswith(f'rm -rf /copies/fixture-install/{key}')
        removals.append(key)
        if edge == 'ssh-completed':
            stopped = True

    def sweep():
        if generation_edge:
            return maintenance._reconcile_delegated_runs(lambda: set())

        def running():
            return not stopped

        return custody.reconcile_orphaned_runs(tmp_path, set(), gateway_factory=fails_if_opened,
            observe_pending=running, replay_pending=running, attach_remote=running)

    if generation_edge:
        monkeypatch.setattr(maintenance, 'DATA_DIR', tmp_path)
        monkeypatch.setattr(queue, 'PENDING', [])
        monkeypatch.setattr(claudexor_daemon, 'read_owned_gateway', fails_if_opened)
        monkeypatch.setattr(claudexor_daemon, 'ensure_owned_gateway', lambda **_: fails_if_opened())
        assert not maintenance._stop_requested()  # neither late event has arrived

    if edge == 'restart-attach-lock':
        facts = {**ref, 'transport_uid': 1000, 'engine_owner_uid': 1000}
        attach_lock = remote_engines._tunnel_dir(ref['connection']) / 'attach.lock'
        take, release = platform_layer.acquire_exclusive_file_lock, platform_layer.release_exclusive_file_lock

        def lock(path, **_kwargs):
            nonlocal stopped
            if path != attach_lock:
                return take(path, **_kwargs)
            if not bindings:
                stopped = True
                bindings.append(ref)  # first attempt reached the actual attach path
                monkeypatch.setattr(owned_shutdown._GENERATION_STOP, 'deadline', 1.0)
            return 3

        monkeypatch.setattr(platform_layer, 'acquire_exclusive_file_lock', lock)
        monkeypatch.setattr(platform_layer, 'release_exclusive_file_lock',
                            lambda path, fd: release(path, fd) if path != attach_lock else None)
        monkeypatch.setattr(remote_engines, 'engine_connection', lambda name, *a, **k: {**ref, 'name': name})
        monkeypatch.setattr(remote_engines, 'published', lambda *_: None)
        monkeypatch.setattr(remote_engines, '_stop_tunnel', lambda *_: (
            tunnel_effects.append('stop') or {'stopped': [], 'unconfirmed': []}))
        monkeypatch.setattr(remote_engines, '_unpublish', lambda *_: tunnel_effects.append('unpublish'))
        monkeypatch.setattr(remote_engines, '_note', lambda *_a, **_k: None)
        monkeypatch.setattr(remote_engines, '_open_tunnel', lambda *_: tunnel_effects.append('open') or facts)
        monkeypatch.setattr(remote_engines, 'RemoteEngineGateway', lambda candidate: SimpleNamespace(
            tunnel=dict(candidate), engine_ref=dict(ref), store_identity=ref['store'], handshake=lambda: None,
            close=lambda: None))
    else:
        monkeypatch.setattr(remote_workspace, '_bound_host', bound_host)
    monkeypatch.setattr(remote_engines, 'run_ssh', remove)
    with monkeypatch.context() as race:
        race.setattr(deadline, '_held', held_until_stop)
        race.setattr(deadline, '_load', load_until_stop)
        first = sweep()
    assert stopped
    committed = edge == 'ssh-completed'
    if not generation_edge:
        assert [row['action'] for row in first] == ([retirement.RUNLESS_RETIRED] if committed else [])
    assert removals == ([key] if committed else [])
    assert not tunnel_effects
    assert bindings == ([ref] if committed or edge in {'ssh-binding-read', 'restart-attach-lock'} else [])
    if edge in {'permission-read', 'write-reread', 'marker-read', 'restart-permission-read', 'panic-permission-read'}:
        assert deadline.read(key)['state'] == ('terminal' if edge == 'marker-read' else 'unconfirmed')
        assert marker.exists()
    if edge in {'ssh-binding-read', 'restart-attach-lock'}:
        assert deadline.read(key)['state'] == 'terminal' and not marker.exists()
    with store.open_store(tmp_path, write=False) as txn:
        assert txn.get_row(retirement.RUNLESS_DUTIES, key) == (None if committed else duty)

    stopped = False
    if generation_edge:  # the next open server generation serves the same durable duty
        monkeypatch.setattr(owned_shutdown, '_GENERATION_STOP', owned_shutdown._Stop())
        monkeypatch.setattr(server_control, '_restart_stop_requested', False)
        sweep()
    else:
        assert [row['action'] for row in sweep()] == ([] if committed else [retirement.RUNLESS_RETIRED])
    assert not marker.exists() and removals == ([] if edge in {'unstaged', 'sealed-turn'} else [key])
    if edge == 'restart-attach-lock':
        assert tunnel_effects == ['stop', 'unpublish', 'open']
    if edge == 'write-reread':
        assert deadline.read(key)['owed_stop'] is True  # preserved in the record after the live marker was removed
    with store.open_store(tmp_path, write=False) as txn:
        assert txn.get_row(retirement.RUNLESS_DUTIES, key) is None


def test_post_stop_reset_releases_only_the_dead_controllers_remote_unsent_reservation(tmp_path, monkeypatch):
    from ouroboros import delegate_custody as custody, delegate_invocation as inv, execution_domain, review_operation
    from supervisor.state_initialization import _delegated_run_blockers

    _, owed, sender = _panic_before_staging(tmp_path, monkeypatch, reserved=True)
    measured = review_operation.controller_state

    def offline():
        raise ClaudexorUnavailable('remote_unreachable', 'no attached engine')

    monkeypatch.setattr(execution_domain, 'engine_factory', lambda *_a, **_k: offline)
    monkeypatch.setattr(review_operation, 'controller_state', lambda _: 'alive')
    assert _delegated_run_blockers(tmp_path, cleared=False) == ['delegated_starts_unknown:1']
    monkeypatch.setattr(review_operation, 'controller_state', measured)
    # Only the Reset's explicit reservation check may retire a first handoff, not the ordinary sweep.
    custody.reconcile_orphaned_runs(tmp_path, set(), attach_remote=False, gateway_factory=offline)
    assert custody.invocation_record(tmp_path, 'inv')['state'] == 'pending'
    assert _delegated_run_blockers(tmp_path, cleared=False) == []
    assert custody.invocation_record(tmp_path, 'inv')['state'] == 'failed_definite'
    with store.open_store(tmp_path, write=False) as txn:
        failure = txn.get_row('custody_refused', 'inv')['failure']
    assert failure['stop_intent_id'] == owed['containment_fault']['event_id']
    assert failure['handoff'] == inv.HANDOFF_UNSENT and failure[inv.CLAIM_SENDER] == sender
    assert failure['expected_phase'] is None and not failure.get('start_sent')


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
