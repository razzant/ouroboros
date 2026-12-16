"""Per-connection custody beneath the shared prepare-ahead driver."""
import asyncio
import json
from contextlib import nullcontext

import pytest

from ouroboros import usage_accounting as ua
from ouroboros.contracts.live_conversation import LiveHost, LiveOptions
from ouroboros.contracts.realtime import RealtimeSetupError
from tests._live_world import host_world as host_world
from tests.test_live_host_settlement import tariff


async def _await_consumer_entry(entered, session_task):
    """An early setup failure must reach the test instead of leaving it waiting for entry."""
    waiter = asyncio.create_task(entered.wait())
    try:
        await asyncio.wait({waiter, session_task}, return_when=asyncio.FIRST_COMPLETED)
        if session_task.done():
            session_task.result()
            assert entered.is_set(), 'session ended without entering its consumer'
    finally:
        waiter.cancel()
        await asyncio.gather(waiter, return_exceptions=True)


def test_consumer_entry_wait_preserves_a_setup_failure():
    failure = RealtimeSetupError('fixture_refused', 'synthetic early setup failure')

    async def refuse():
        raise failure

    async def run():
        entered = asyncio.Event()
        first = asyncio.create_task(refuse())
        with pytest.raises(RealtimeSetupError) as raised:
            await _await_consumer_entry(entered, first)
        assert raised.value is failure and not entered.is_set()
        assert asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(run())


def test_old_host_port_default_keeps_sequential_sessions():
    assert asyncio.run(LiveHost.prepare_session(object(), LiveOptions())) is None
    assert LiveHost.tool_results_delivered(object(), ()) is None


@pytest.mark.parametrize('close_error, preparation_failure', [
    pytest.param(False, None, id='False'), pytest.param(True, None, id='True'),
    pytest.param(False, 'before prepare', id='failed-before-prepare'),
    pytest.param(False, 'after prepare', id='failed-after-prepare'),
])
def test_retired_connection_settles_its_quote_and_journal_after_switch(host_world, close_error, preparation_failure):
    host = host_world.host
    host.quote = tariff(input_cost_per_second=.01)
    failure = RealtimeSetupError('fixture_failure', 'synthetic preparation failure')
    async def run():
        entered, retire, close_entered, close_release = (asyncio.Event() for _ in range(4))
        def sample(session, seconds):
            session.observe('usage', json.dumps({'usage': {'connected_seconds': seconds}, 'raw_usage': {}}))
        async def old(session):
            sample(session, 4)
            async def close():
                close_entered.set()
                await close_release.wait()
                sample(session, 9)
                session.closed = True
                if close_error:
                    raise RuntimeError('Synthetic retired close error')
            session.close = close
            entered.set()
            await retire.wait()
        scope = ua.UsageScope(drive_root=host.ctx.drive_root, task_id=host.ctx.task_id)
        expected = pytest.raises(RealtimeSetupError) if preparation_failure is not None else nullcontext()
        with expected as raised, ua.usage_scope(scope):
            first = asyncio.create_task(host.session(old, LiveOptions()))
            try:
                await _await_consumer_entry(entered, first)
                first_physical = host._physical_context
                host.quote = tariff(input_cost_per_second=.02)
                if preparation_failure == 'before prepare':
                    raise failure
                next_connection = await host.prepare_session(LiveOptions())
                assert host.connection_number == 1 and host._physical_context is first_physical
                assert host._connection_quote['entry']['input_cost_per_second'] == .01
                if preparation_failure == 'after prepare':
                    raise failure
                retire.set()
                await first
                await close_entered.wait()

                async def new(session):
                    assert host.connection_number == 2
                    sample(session, 3)
                    close_release.set()
                    if close_error:
                        with pytest.raises(RuntimeError, match='Synthetic retired close error'):
                            await host._connection_tasks[0]
                    else:
                        await host._connection_tasks[0]
                    assert host._connection_accounting and host._connection_quote['entry']['input_cost_per_second'] == .02

                await next_connection.run(new)
                await next_connection.task
            finally:
                # Release this fixture's own waits even if prepare or an assertion
                # raises; otherwise the old lease can still own its pending close.
                retire.set()
                close_release.set()
                await asyncio.gather(first, return_exceptions=True)
                # Once released, let the old lease finish its own close. Do not let
                # finish() cancel it, or let a second exception replace the preparation error.
                await asyncio.gather(*host._connection_tasks[:1], return_exceptions=True)
                await host.finish()  # settles any prepared but unadopted lease
        if preparation_failure is not None:
            assert raised.value is failure
            first.result()  # joining with return_exceptions above is cleanup, not acceptance
            retired, *prepared = host._connection_tasks
            retired.result()
            for task in prepared:
                if not task.cancelled():  # finish may cancel the unadopted successor
                    task.result()
            assert retire.is_set() and close_release.is_set()
            opened = [session for session in host_world.sessions if session.opened]
            assert len(opened) == (2 if preparation_failure == 'after prepare' else 1)
            assert all(session.closed for session in opened)
            assert [c.get('cleanup_failure') for c in host.timing['connections']] == [None] * len(opened)
            # This test owns the loop; check before asyncio.run() cancels leftovers.
            assert asyncio.all_tasks() == {asyncio.current_task()}
            return
        rows = ua.read_usage_records(host.ctx.drive_root)
        assert [r['cost_usd'] for r in rows] == pytest.approx([.04, .06, .05])
        host.wire.flush()
        samples = [(r['connection'], json.loads(r['raw'])['usage']['connected_seconds'])
                   for r in map(json.loads, host.wire_path.read_text().splitlines()) if r['direction'] == 'usage']
        assert samples == [(1, 4), (2, 3), (1, 9)]
        assert ('cleanup_failure' in host.timing['connections'][0]) is close_error

    asyncio.run(run())


def test_changed_canonical_prefix_rejects_prepared_projection_without_overwriting_it(host_world):
    host = host_world.host
    async def run():
        lease = await host.prepare_session(LiveOptions())
        host.messages[0]['content'] += '\nExact new owner-authored prefix.'
        expected = host.messages[0]['content']
        with pytest.raises(RealtimeSetupError, match='prepared_stale'):
            await lease.run(lambda session: asyncio.sleep(0))
        await lease.close()
        assert host.messages[0]['content'] == expected
        assert host_world.sessions[-1].closed
    asyncio.run(run())


@pytest.mark.parametrize('journal', ['PERSIST', 'WAL'])
@pytest.mark.parametrize('outcome', ['early', 'late_with_incumbent', 'late_with_busy_incumbent', 'late_without_incumbent'])
def test_the_unsent_replacement_checks_the_direct_window_and_rechecks_a_serving_incumbent(
    host_world, monkeypatch, outcome, journal,
):
    """A real rolled-back contention and successful read, with only this lease's decision clock controlled."""
    import time
    from contextlib import closing
    from types import SimpleNamespace

    from ouroboros import config, live_connections, live_usage, store, usage_store
    from ouroboros.usage_ledger import UsageLockUnavailable
    from tests._store_journal_shared import exclusive_hold, use_journal

    host = host_world.host
    root, now, reads = host.ctx.drive_root, [0.0], []
    path = root / usage_store.STORE_REL
    use_journal(monkeypatch, journal)
    usage_store.migrate_from_journal(root, initialize_journal=True)
    assert store.wal_file(path) is (journal == 'WAL')
    target = False
    incumbent_gap = None
    read = live_usage.check_live_budget
    monkeypatch.setattr(config, 'get_task_idle_timeout_sec', lambda: 1)
    monkeypatch.setattr(live_connections, 'time', SimpleNamespace(monotonic=lambda: now[0], time=time.time))

    def budget(**kwargs):
        nonlocal incumbent_gap
        if not target:
            return read(**kwargs)
        recheck_busy = outcome == 'late_with_busy_incumbent' and reads == ['busy', 'fresh']
        if not reads or recheck_busy:
            # A WAL write transaction alone would not block a reader. Hold the file itself.
            with closing(exclusive_hold(path)) as writer:
                try:
                    read(**kwargs)
                except UsageLockUnavailable as exc:
                    assert exc.reason == 'contention' and exc.rollback_confirmed is True
                    reads.append('busy')
                    if recheck_busy:
                        incumbent_gap = exc
                    raise
                else:
                    pytest.fail('the exclusive holder did not block the real usage read')
                finally:
                    writer.rollback()
        answer = read(**kwargs)
        if reads == ['busy']:
            now[0] = .5 if outcome == 'early' else 2.0  # the successful read itself can return late
        reads.append('fresh')
        return answer

    monkeypatch.setattr(live_usage, 'check_live_budget', budget)

    def opened_sessions():
        # The fit also constructs wire-only sessions; only open() gives a fixture transport custody.
        return [session for session in host_world.sessions if session.opened]

    async def run():
        nonlocal target
        entered, release = asyncio.Event(), asyncio.Event()

        async def serve(_):
            entered.set()
            await release.wait()

        async def use(_):
            assert host.connection_number == 2

        first = asyncio.create_task(host.session(serve, LiveOptions()))
        try:
            await asyncio.wait_for(_await_consumer_entry(entered, first), 15)
            [incumbent] = opened_sessions()
            if outcome == 'late_without_incumbent':
                release.set()
                await first
            target = True
            if outcome == 'early':
                lease = await host.prepare_session(LiveOptions())
                assert lease is not None and opened_sessions() == [incumbent, lease.session]
                assert reads == ['busy', 'fresh', 'fresh']
            else:
                with pytest.raises(live_connections.OpeningBudgetExpired) as raised:
                    if outcome == 'late_without_incumbent':
                        await host.session(use, LiveOptions())
                    else:
                        await host.prepare_session(LiveOptions())
                assert raised.value.incumbent_checked is (outcome == 'late_with_incumbent')
                if outcome == 'late_with_busy_incumbent':
                    assert reads == ['busy', 'fresh', 'busy']
                    assert incumbent_gap is not None and raised.value.__cause__ is incumbent_gap
                else:
                    assert reads == (['busy', 'fresh', 'fresh'] if outcome == 'late_with_incumbent' else ['busy', 'fresh'])
                assert opened_sessions() == [incumbent]
                assert incumbent.closed is (outcome == 'late_without_incumbent')
        finally:
            release.set()
            try:
                await first
            finally:
                await host.finish()
        opened = opened_sessions()
        assert len(opened) == (2 if outcome == 'early' else 1)
        assert all(session.closed for session in opened)
        assert all(task.done() for task in host._connection_tasks)
        assert asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(run())


@pytest.mark.parametrize('phase', ['unopened', 'adoption'])
@pytest.mark.parametrize('rollback', [True, False])
def test_current_store_billing_lookup_is_money_and_needs_rollback_proof(host_world, monkeypatch, phase, rollback):
    from ouroboros import usage_admission
    from ouroboros.store import StoreBusy

    host = host_world.host
    lookup = usage_admission.task_billing_fields
    refusal = StoreBusy('synthetic contention while reading group binding', reason='contention')
    refusal.rollback_confirmed = rollback
    gaps, admitted = [], []

    def read_group(*args, **kwargs):
        if not gaps and bool(host_world.sessions and host_world.sessions[-1].opened) == (phase == 'adoption'):
            gaps.append(phase)
            raise refusal
        return lookup(*args, **kwargs)

    async def consume(session):
        admitted.append(session.opened)

    monkeypatch.setattr(usage_admission, 'task_billing_fields', read_group)
    with ua.usage_scope(ua.UsageScope(drive_root=host.ctx.drive_root, task_id=host.ctx.task_id)):
        if rollback:
            asyncio.run(host.session(consume, LiveOptions()))
            assert admitted == [True]
        else:
            with pytest.raises(StoreBusy) as raised:
                asyncio.run(host.session(consume, LiveOptions()))
            assert raised.value is refusal and not admitted
    assert gaps == [phase]


def test_adoption_waits_for_a_strict_control_read_without_receiving_early(host_world, monkeypatch):
    """A transient controls-store conflict at adoption is not a paid-opening timeout or a transport error."""
    from ouroboros.store import StoreBusy

    host = host_world.host
    owner = host.ctx.model_wait_context
    control = owner.control_reason
    reads, admitted = [], []

    def strict_control(*, strict_current):
        assert strict_current
        after_open = host_world.sessions and host_world.sessions[-1].opened
        if after_open and not reads:
            reads.append('busy')
            raise StoreBusy('synthetic busy task controls', reason='contention')
        reason = control(strict_current=strict_current)
        if after_open:
            reads.append('fresh')
        return reason

    async def consume(session):
        assert reads == ['busy', 'fresh'], 'a failed read does not authorize consume'
        admitted.append(session.opened)

    monkeypatch.setattr(owner, 'control_reason', strict_control)
    asyncio.run(host.session(consume, LiveOptions()))
    assert admitted == [True]
