"""Cancellation waits for owned effects, then still terminates the caller."""
import asyncio
import threading
from types import SimpleNamespace

import pytest

from ouroboros.live_conversation import ConversationHost
from ouroboros.realtime_session import joined
from tests._live_world import host_world as host_world


@pytest.mark.parametrize('cancel', [False, True])
@pytest.mark.parametrize('fails', [False, True])
def test_joined_preserves_cancellation_and_the_owned_outcome(cancel, fails):
    async def run():
        entered, release = asyncio.Event(), asyncio.Event()
        settled = []
        async def work():
            entered.set()
            await release.wait()
            settled.append(True)
            if fails:
                raise ValueError('owned failure')
            return 'owned result'
        waiting = asyncio.create_task(joined(work()))
        await entered.wait()
        if cancel:
            waiting.cancel()
            await asyncio.sleep(0)
            waiting.cancel()
            await asyncio.sleep(0)
            assert not waiting.done() and not settled
        release.set()
        if fails:
            with pytest.raises(ValueError, match='owned failure'):
                await waiting
        elif cancel:
            with pytest.raises(asyncio.CancelledError):
                await waiting
        else:
            assert await waiting == 'owned result'
        assert settled == [True]
    asyncio.run(run())


def mailbox_host(monkeypatch, tmp_path):
    from ouroboros import loop_round_limits
    entered, release = threading.Event(), threading.Event()
    checkpoints = []
    row = {'role': 'user', 'content': 'Retain the completed drain.'}
    def drain(rows, *args, **kwargs):
        entered.set()
        assert release.wait(30)
        rows.append(row)
        return {}
    monkeypatch.setattr(loop_round_limits, '_drain_incoming_messages', drain)
    host = SimpleNamespace(incoming=object(), _tools_lock=asyncio.Lock(),
        ctx=SimpleNamespace(drive_root=tmp_path, task_id='mailbox-cancellation'),
        event_queue=None, owner_seen=set(), messages=[], schemas=[], _context_changed=lambda: None,
        checkpoint=checkpoints.append, model=SimpleNamespace(vision=True))
    host.mailbox = lambda: ConversationHost.mailbox(host)
    return host, entered, release, checkpoints, row


@pytest.mark.parametrize('cancel', [False, True])
def test_real_mailbox_joins_drain_retains_rows_and_propagates_cancel(monkeypatch, tmp_path, cancel):
    async def run():
        host, entered, release, checkpoints, row = mailbox_host(monkeypatch, tmp_path)
        task = asyncio.create_task(host.mailbox())
        try:
            assert await asyncio.to_thread(entered.wait, 30)
            if cancel:
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done()
            release.set()
            if cancel:
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                assert await task == [row]
            assert host.messages == [row] and checkpoints == ['ready']
            assert host._pending_mail_answer, 'a committed drain owns its answer even when its waiter was cancelled'
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)
    asyncio.run(run())


@pytest.mark.parametrize('cancel', [False, True])
@pytest.mark.parametrize('stop', [False, True])
def test_cancelled_mailbox_keeps_drained_control_for_the_call(host_world, monkeypatch, cancel, stop):
    """The real typed drain consumes a control before its waiter is cancelled; the call's control check still sees it."""
    import queue
    from ouroboros import loop_round_limits
    from ouroboros.contracts.realtime import RealtimeSetupError
    from ouroboros.owner_mailbox import KIND_FINALIZE_NOW, write_owner_message

    host = host_world.host
    host.incoming = queue.Queue()
    entered, release = threading.Event(), threading.Event()
    original = loop_round_limits._drain_incoming_messages
    if stop:
        assert write_owner_message(host.ctx.drive_root, 'synthetic finalize', host.ctx.task_id,
                                   msg_id='joined-stop', kind=KIND_FINALIZE_NOW)

    def drain(*args, **kwargs):
        controls = original(*args, **kwargs)
        assert bool(controls.get('finalize_now')) == stop
        entered.set()
        assert release.wait(30)
        return controls

    monkeypatch.setattr(loop_round_limits, '_drain_incoming_messages', drain)

    async def run():
        task = asyncio.create_task(host.mailbox())
        try:
            assert await asyncio.to_thread(entered.wait, 30)
            if stop:
                assert 'joined-stop' in host.owner_seen
            if cancel:
                task.cancel()
                await asyncio.sleep(0)
            release.set()
            if cancel:
                with pytest.raises(asyncio.CancelledError):
                    await task
            elif stop:
                with pytest.raises(RealtimeSetupError, match='owner_stop'):
                    await task
            else:
                assert await task == []
            if cancel and stop:
                with pytest.raises(RealtimeSetupError, match='owner_stop'):
                    await host.check()
            elif not stop:
                await host.check()
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)
    asyncio.run(run())


def test_feature_renewal_joins_cancelled_real_mailbox(monkeypatch, tmp_path):
    from skills.live_conversation.driver import _Call
    async def run():
        host, entered, release, checkpoints, row = mailbox_host(monkeypatch, tmp_path)
        transition = asyncio.Event()
        host.hub = SimpleNamespace(send_state=lambda *args: transition.set(), closed=False,
                                   ended_by_owner=False, ended_by_ouroboros=False)
        class LocalCall(_Call):
            async def provider(self):
                await asyncio.Event().wait()
            async def peers(self):
                assert await asyncio.to_thread(entered.wait, 30)
                self.renewing = True
        host.state = {}
        call = LocalCall(host)
        before = set(asyncio.all_tasks())
        call.writer = asyncio.create_task(call.save_rows())
        consume = asyncio.create_task(call.consume(SimpleNamespace(final_captions=lambda: [], renewal_ready=True)))
        try:
            await asyncio.wait_for(transition.wait(), 30)
            await asyncio.sleep(0)  # let the first cancellation reach joined()
            release.set()
            done, _ = await asyncio.wait([consume], timeout=5)
            assert consume in done, 'renewal still joins a mailbox loop after its drain settled'
            assert await consume == ''
            assert host.messages == [row] and checkpoints == ['ready']
        finally:
            release.set()
            children = asyncio.all_tasks() - before
            for child in children:
                child.cancel()
            await asyncio.gather(*children, return_exceptions=True)
    asyncio.run(run())


@pytest.mark.parametrize('cancel_stage', [None, 'collection', 'finish'])
@pytest.mark.parametrize('handler_fails', [False, True])
def test_extension_cancellation_drains_the_call_and_preserves_the_primary_outcome(
        monkeypatch, cancel_stage, handler_fails):
    from contextlib import contextmanager, nullcontext

    from ouroboros import call_peers, live_conversation
    from ouroboros import extension_registry_state as registry
    from supervisor import workers

    events, registered = [], []
    watching = asyncio.Event()
    turn = object.__new__(live_conversation.LiveConversationTurn)
    turn.spec = SimpleNamespace(call_id='synthetic', chat_id=1, opened_by='owner')
    turn.config = None
    turn._provider_publication = {}
    turn._lock, turn._closed = threading.Lock(), False
    turn.publish = lambda event: events.append(event['type'])
    ctx = SimpleNamespace(task_id='synthetic', is_direct_chat=True)
    actor = SimpleNamespace(_owner_message_admission_lock=threading.Lock(), _current_task_id=ctx.task_id,
                            _realtime_turn=turn, _accepting_owner_messages=True)

    @contextmanager
    def scope(_feature, work):
        assert work.task is asyncio.current_task()
        registered.append(work)
        try:
            yield
        finally:
            events.append('scope released')

    async def handler(_host):
        await watching.wait()
        if handler_fails:
            raise ValueError('synthetic handler failure')

    async def request_stop(stage):
        if cancel_stage == stage:
            registered[0].cancel()  # the same _LoopWork cancellation used by extension unload
            await asyncio.sleep(0)  # dispatch the cancellation while the selected step is still running

    async def check():
        pass

    async def watch_controls():
        try:
            watching.set()
            await asyncio.Future()
        finally:
            await request_stop('collection')
            events.append('watch drained')

    async def finish():
        assert events == ['watch drained'] and not actor._accepting_owner_messages
        await request_stop('finish')
        events.append('host finished')

    turn.feature = {'handler': handler, 'configure': lambda: None}
    host = SimpleNamespace(check_opening=check, watch_controls=watch_controls, finish=finish, warm=lambda: None,
        trace={}, observe=lambda *_: None, _session_opened=True, executor=SimpleNamespace(shutdown=lambda **_: None),
        wire=SimpleNamespace(close=lambda: events.append('wire closed')))
    hub = SimpleNamespace(input_audio_evidence=dict)
    monkeypatch.setattr(live_conversation, 'ConversationHost', lambda *_: host)
    monkeypatch.setattr(call_peers, 'get_hub', lambda _: hub)
    monkeypatch.setattr(call_peers, 'close_hub', lambda *_, **_kwargs: events.append('hub closed'))
    monkeypatch.setattr(registry, 'extension_work_scope', scope)
    monkeypatch.setattr(registry, 'live_call_work_lease', lambda *_: nullcontext())
    monkeypatch.setattr(workers, 'get_direct_chat_agent', lambda _: actor)

    _, terminal, _ = turn.run(ctx, [], [], task={'origin_message_ref': {'synthetic': True}}, initial_effort='')
    assert events == ['watch drained', 'host finished', 'scope released', 'hub closed', 'wire closed',
                      'conversation_finished']
    assert turn._closed and registered[0].cancel_requested is (cancel_stage is not None)
    if handler_fails:
        assert (terminal['reason_code'], terminal['execution_status']) == ('call_failed', 'infra_failed')
        assert terminal['failure']['message'] == 'synthetic handler failure'
        assert terminal['failure']['origin'].endswith(' in handler')
    elif cancel_stage is not None:
        assert (terminal['reason_code'], terminal['execution_status']) == ('cancelled', 'cancelled')
    else:
        assert (terminal['reason_code'], terminal['execution_status']) == ('finished', 'ok')


@pytest.mark.parametrize('cancel', [False, True])
def test_caption_completes_history_handoff_before_cancel(host_world, monkeypatch, cancel):
    from ouroboros import dialogue_store
    host = host_world.host
    entered, release = threading.Event(), threading.Event()
    original = dialogue_store.append
    def append(*args, **kwargs):
        entered.set()
        assert release.wait(30)
        return original(*args, **kwargs)
    monkeypatch.setattr(dialogue_store, 'append', append)
    async def run():
        task = asyncio.create_task(host.caption('ouroboros', 'Retained speech', 'joined-caption', completed=True))
        try:
            assert await asyncio.to_thread(entered.wait, 30)
            if cancel:
                task.cancel()
            release.set()
            if cancel:
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                await task
            assert ('ouroboros', 'joined-caption') in host.captioned
            assert host.messages[-1]['content'] == 'Retained speech' and host._caption_dirty
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)
    asyncio.run(run())
