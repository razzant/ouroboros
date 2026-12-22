import asyncio
import json
from types import SimpleNamespace

import pytest
from starlette.requests import Request

from ouroboros import remote_deadline as deadline
from ouroboros.gateway import engine_connections
from ouroboros.gateways.claudexor import ClaudexorUnavailable


def _engine():
    ref = dict(kind='remote', connection='example', ssh_host='example', engine_home='/engine', store='s', principal='SHA256:example/1000')
    return SimpleNamespace(tunnel=ref, engine_ref=ref, deadline_capable=True, deadline_boundary='cgroup',
                           deadline_clock=deadline.ServerClock(offset=3600, margin=5, grace=7))


@pytest.mark.parametrize('limit,staged_for,remaining', [(0, 1000, 900), (1300, 1000, 300), (900, 1000, None)])
def test_period_starts_at_post_but_absolute_bound_does_not_move(tmp_path, limit, staged_for, remaining):
    engine, start = _engine(), 1_800_000_000.0
    deadline.start_deadline(engine, {'maxSeconds': limit}, 'i', root=tmp_path, now=start)
    original = deadline.read('i', tmp_path)
    assert original['bound_at'] == (start + limit if limit else None)
    if remaining is None:
        with pytest.raises(ClaudexorUnavailable) as stopped:
            deadline.note_posting(engine, 'i', root=tmp_path, now=start + staged_for)
        assert stopped.value.unsent and not deadline.read('i', tmp_path).get('posted')
        return
    wire = deadline.note_posting(engine, 'i', root=tmp_path, now=start + staged_for)
    current = deadline.read('i', tmp_path)
    target = start + staged_for + remaining
    assert current['bound_at'] == original['bound_at'] and current['requested_local'] == target
    assert deadline._epoch(wire['at']) == target + 3600 - 5 - 7
    with pytest.raises(ClaudexorUnavailable) as rejected:
        deadline.note_posting(engine, 'i', root=tmp_path, now=start + staged_for + 1)
    assert rejected.value.code == 'remote_start_not_replayed' and not getattr(rejected.value, 'unsent', False)


@pytest.mark.parametrize('failure', ['stop', 'storage'])
def test_staged_start_does_not_get_a_wire_deadline_after_stop_or_failed_write(tmp_path, monkeypatch, failure):
    engine, start = _engine(), 1_800_000_000.0
    deadline.start_deadline(engine, {}, 'i', root=tmp_path, now=start)
    if failure == 'stop':
        deadline._mark(tmp_path, 'i', 'stop')
    else:
        def unwritable(*_args, **_kwargs):
            raise OSError('fixture storage failure')
        monkeypatch.setattr(deadline, '_write', unwritable)
    with pytest.raises(ClaudexorUnavailable) as refused:
        deadline.note_posting(engine, 'i', root=tmp_path, now=start + 10)
    assert refused.value.unsent and not deadline.read('i', tmp_path).get('posted')
    assert refused.value.code == ('remote_start_stopped' if failure == 'stop' else 'remote_permission_unwritten')


def _panic_input(monkeypatch, read, *, latched=False):
    """Local stand-ins only: this process's Panic latch and the reader of the installation's Panic input."""
    monkeypatch.setattr('ouroboros.server_control.panic_termination_requested', lambda: latched)
    monkeypatch.setattr('ouroboros.installation_stop.panic_input', read)


@pytest.mark.parametrize('when, code', [('staging', 'remote_permission_unwritten'),
                                        ('posting', 'remote_start_control_unreadable')])
@pytest.mark.parametrize('error', [PermissionError('fixture: unreadable'),
                                   UnicodeDecodeError('utf-8', b'\xff', 0, 1, 'fixture: not text')],
                         ids=['oserror', 'not-text'])
def test_an_unreadable_panic_input_is_a_proven_no_send_never_a_panic_or_a_bare_error(tmp_path, monkeypatch, when,
                                                                                    code, error):
    """The input cannot be read before the posting mark (``staging``) or after it (``posting``): the start is refused
    with its typed local no-send, whose exact mark ``note_unsent`` then closes, and nothing says a Panic was pressed."""
    engine, start = _engine(), 1_800_000_000.0
    deadline.start_deadline(engine, {}, 'i', root=tmp_path, now=start)

    def unreadable(root):
        if when == 'posting' and not (deadline.read('i', root) or {}).get('posted'):
            return {}  # readable until this start's posting mark is written
        raise error

    _panic_input(monkeypatch, unreadable)
    with pytest.raises(ClaudexorUnavailable) as refused:
        deadline.note_posting(engine, 'i', root=tmp_path, now=start + 10)
    failure = refused.value
    assert failure.code == code and failure.unsent is True
    causes, cause = [], failure.__cause__
    while cause is not None:  # the unreadable input stays reachable behind the typed refusal
        causes.append(cause)
        cause = cause.__cause__
    assert error in causes
    # The gateway reports that no run request left. Staging may already have transferred inputs.
    detail = str(failure)
    assert ('permission was not confirmed saved' if when == 'staging' else 'could not be read') in detail
    assert all(claim not in detail for claim in ('Nothing was sent', 'stopped', 'Panic pressed'))
    assert bool(deadline.read('i', tmp_path).get('posted')) is (when == 'posting')
    assert deadline.start_proven_unrun(failure)
    assert deadline.note_unsent(engine, 'i', failure, root=tmp_path) is True
    record = deadline.read('i', tmp_path)
    assert record['state'] == 'terminal' and record['ended'] == code


def test_a_retried_unsent_start_whose_panic_input_is_not_text_is_refused_typed_too(tmp_path, monkeypatch):
    engine, start = _engine(), 1_800_000_000.0
    deadline.start_deadline(engine, {}, 'i', root=tmp_path, now=start)  # the first attempt, never sent

    def not_text(root):
        raise UnicodeDecodeError('utf-8', b'\xff', 0, 1, 'fixture')

    _panic_input(monkeypatch, not_text)
    with pytest.raises(ClaudexorUnavailable) as refused:
        deadline.start_deadline(engine, {}, 'i', root=tmp_path, now=start + 5)
    assert refused.value.code == 'remote_permission_unwritten' and refused.value.unsent is True
    assert deadline.start_proven_unrun(refused.value) and 'Nothing was sent' in str(refused.value)


def test_the_local_panic_latch_answers_before_the_input_is_read(tmp_path, monkeypatch):
    engine, start = _engine(), 1_800_000_000.0
    deadline.start_deadline(engine, {}, 'i', root=tmp_path, now=start)
    _panic_input(monkeypatch, lambda root: pytest.fail('the latch is final: nothing reads the input'), latched=True)
    with pytest.raises(ClaudexorUnavailable) as stopped:
        deadline.note_posting(engine, 'i', root=tmp_path, now=start + 10)
    assert stopped.value.code == 'remote_start_stopped' and stopped.value.unsent is True


@pytest.mark.parametrize('error', [PermissionError('fixture: unreadable'),
                                   UnicodeDecodeError('utf-8', b'\xff', 0, 1, 'fixture: not text')],
                         ids=['oserror', 'not-text'])
def test_a_renewal_pass_asks_no_engine_while_the_panic_input_is_unreadable(tmp_path, monkeypatch, error):
    """The pass ends unanswered (the renewer logs it and waits for the next one): nothing is renewed on a guess."""
    def unreadable(root):
        raise error

    _panic_input(monkeypatch, unreadable)
    with pytest.raises(type(error)):
        deadline.renew_due(tmp_path, gateway_for=lambda record: pytest.fail('no engine is asked'))


def test_end_bound_uses_that_snapshots_measured_margin_and_grace():
    clock, local = deadline.ServerClock(offset=-10, margin=5, grace=7), 1_800_000_000.0
    record = {'grace': 7}
    deadline._confirm(record, {'at': deadline._iso(local - 10), 'revision': 1, 'state': 'armed'}, clock)
    assert deadline.view(record)['ends_at'] == local + 5 + 7
    record['confirmed'].pop('margin')
    assert deadline.view(record)['ends_at'] is None


def _permission(raw):
    async def receive():
        return {'type': 'http.request', 'body': raw}
    request = Request({'type': 'http', 'path_params': {'invocation': 'i'}}, receive)
    return asyncio.run(engine_connections.api_remote_session_permission(request))


def test_permission_reports_unconfirmed_storage_without_a_new_press(monkeypatch):
    def lost(invocation_id, policy, *, finish_until):
        assert (invocation_id, policy, finish_until) == ('i', 'stop', None)
        raise deadline.RecordUnwritten('contention')
    monkeypatch.setattr(deadline, 'change_policy', lost)
    result = _permission(b'{"policy":"stop"}')
    assert result.status_code == 200 and json.loads(result.body)['outcome'] == 'unconfirmed'
