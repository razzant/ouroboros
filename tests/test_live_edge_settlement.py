"""A serving connection keeps the call through its successor's checks and failures (#4555, review round EDGEREV1).

Over the real stack: what adoption would refuse is decided while the incumbent still owns its socket, the owner's
words reach the serving connection while a candidate prepares, and a candidate's failure is settled.
"""
import asyncio
import json
import threading

import pytest

from tests._extension_loader_shared import _clear_loader_state  # noqa: F401
from tests._live_stack import stack
from tests._live_world import host_world as host_world
from tests.test_grok_openai_protocol import drain, make, providers as providers
from tests.test_live_stack_preparation import request


@pytest.mark.parametrize("large", [False, True], ids=["fitting-tail", "unfitting-tail"])
def test_a_ready_successors_tail_is_judged_while_the_incumbent_serves(host_world, monkeypatch, large):
    """An owner turn typed after the successor sealed its fit (EDGEREV1 Astra 1, Grok 1). A tail that fits is caught up
    on the adopted successor; one that does not is measured before the incumbent retires, so the incumbent keeps the call
    and takes the words, instead of a sequential fit ending it with context_capacity."""
    async def exercise():
        async with stack(host_world, monkeypatch, "gemini") as run:
            first = run.wire
            quiet = run.call.quiet
            allow = threading.Event()
            monkeypatch.setattr(run.call, "quiet", lambda: allow.is_set() and quiet())
            try:
                await request(run)
                await run.wait(lambda: run.call.preparing is not None and run.call.preparing.done(), 45)
                marker = "EDGE-OWNER-TAIL-END"
                words = "A large synthetic owner turn typed while a successor waits. " * (10400 if large else 1) + marker
                run.mail.put({"text": words, "msg_id": "owner-after-seal"})
                await run.wait(lambda: any(marker in str(row.get("content")) for row in run.host.messages), 45)
            finally:
                allow.set()
            writes = lambda: [sum(marker in json.dumps(e) for e in wire.sent) for wire in run.provider.connections]
            await run.wait(lambda: run.running.done() or bool(writes()[0 if large else -1]), 85)
            seen = writes(), first.closed, run.running.done()
        print("TAIL", large, seen, run.result[1].get("reason_code"), flush=True)
        if large:  # the incumbent kept the call and took the words; the refused candidate never wrote them
            assert seen[0] == [1, 0] and not seen[1] and not seen[2], seen
        else:  # held for the ready successor, which caught up on them once
            assert seen[0] == [0, 1], seen
        assert run.result[1].get("reason_code") == "finished", run.result
    asyncio.run(exercise())


def test_owner_words_reach_the_serving_connection_while_a_candidate_prepares(host_world, monkeypatch):
    """Typed owner words that fit are written to the serving connection at once, not held for a fit still being made:
    the next answer is given with them (EDGEREV1 Astra 1, P5 steering). Written once on that connection."""
    from ouroboros.contracts.realtime import RealtimeSetupError

    async def exercise():
        async with stack(host_world, monkeypatch, "openai") as run:
            first = run.wire
            started, release = threading.Event(), threading.Event()

            async def slow_refusal(options):
                started.set()
                while not release.is_set():
                    await asyncio.sleep(.01)
                error = RealtimeSetupError("context_capacity", "synthetic failed candidate")
                error.source_revision = run.host._history_version
                error.source_snapshot = run.host.refit_snapshot()
                raise error
            monkeypatch.setattr(run.host, "prepare_session", slow_refusal)
            marker, answer = "EDGE-OWNER-STEERING", "A separate question answered on the serving connection."
            try:
                await request(run)
                await run.wait(started.is_set, 20)
                run.mail.put({"text": marker, "msg_id": "typed-while-preparing"})
                await run.wait(lambda: any(marker in str(e) for e in first.sent), 30)
                run.provider.script.append(("say", answer))
                await run.owner_says("Please answer this new spoken question.")
                await run.wait(lambda: answer in first.spoken, 30)
            finally:
                release.set()
            await run.wait(lambda: run.call.preparing is None, 30)
            await run.quiet()
            assert sum(marker in str(e) for e in first.sent) == 1
    asyncio.run(exercise())


class _Lease:
    """A ready candidate as the driver reads it: stale or not, its waiting reader's outcome, a close that may yield to
    an event the test injects."""
    def __init__(self, *, stale=True, reader_error=None, on_close=None):
        self._stale, self._on_close = stale, on_close
        self.reader = None
        if reader_error is not None:
            async def failed():
                raise reader_error
            self.reader = type("Reader", (), {"task": asyncio.ensure_future(failed())})()

    def catch_up(self):
        return True

    def stale(self):
        return self._stale

    async def close(self):
        if self._on_close is not None:
            self._on_close()


async def _ready(lease):
    if lease.reader is not None:
        await asyncio.gather(lease.reader.task, return_exceptions=True)
    future = asyncio.get_running_loop().create_future()
    future.set_result(lease)
    return future


def _call(host, *, wedged=False):
    from types import SimpleNamespace
    from skills.live_conversation.driver import _Call
    call = _Call(host)
    call.session = SimpleNamespace(language_update_unanswered=wedged, selected=None)
    call.wedged = (call.session, None) if wedged else None  # its language wait expired unanswered
    call.delivered_catalog = tuple(host.schemas)
    return call


def test_one_predicate_keeps_a_wedged_incumbents_switch_on_every_settlement_path(host_world):
    """An incumbent wedged behind an unanswered language update cannot serve (EDGEREV1 Carbon F1, Neon F6, Opus F-D,
    Astra 3): a capacity refusal, a stale successor and the retry latch all keep its switch compulsory, while a
    healthy incumbent's are settled and latched."""
    from ouroboros.contracts.realtime import RealtimeSetupError
    host = host_world.host

    async def exercise():
        for wedged in (False, True):
            call = _call(host, wedged=wedged)
            call.renewing = True
            attempt = call.open_attempt = object()
            call.tool_refit.set()

            async def refused():
                error = RealtimeSetupError("context_capacity", "synthetic refusal")
                error.source_revision = host._history_version
                raise error
            call.preparing = asyncio.create_task(refused())
            await asyncio.gather(call.preparing, return_exceptions=True)
            await call.check_preparation()
            assert (call.renewing, call.tool_refit.is_set()) == (wedged, wedged), wedged
            assert call.open_attempt is (attempt if wedged else None)
            assert (call.request_renewal() is False) is not wedged, "the latch holds only a writable incumbent"

            call = _call(host, wedged=wedged)
            call.failed_preparation_revision, call.release_first, call.renewing = host._history_version, True, True
            call.preparing = await _ready(_Lease())
            assert await call.settle_stale_successor() is True
            assert call.renewing is wedged, wedged
    asyncio.run(exercise())


def test_a_candidates_own_close_is_settled_and_a_call_wide_refusal_is_not(host_world):
    """A raw close (1007) of the candidate's socket is the candidate's, never a reason to wait on the serving reader
    (EDGEREV1 Neon F1, Astra 2); a call-wide refusal, from its open or read by its waiting reader, still ends the call
    (Neon F5)."""
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close
    from ouroboros.contracts.realtime import RealtimeSetupError
    host = host_world.host

    async def exercise():
        for error, settled in ((ConnectionClosedError(Close(1007, "oversized setup"), None), True),
                               (RealtimeSetupError("budget_exhausted", "shared limit"), False)):
            call = _call(host)
            call.renewing = True

            async def fail():
                raise error
            call.preparing = asyncio.create_task(fail())
            await asyncio.gather(call.preparing, return_exceptions=True)
            if settled:
                await call.check_preparation()
                assert call.preparing is None and not call.renewing
            else:
                with pytest.raises(RealtimeSetupError):
                    await call.check_preparation()
        for error, settled in ((RealtimeSetupError("prepared_stale", "its transport"), True),
                               (RealtimeSetupError("budget_exhausted", "shared limit"), False)):
            call = _call(host)
            call.renewing = True
            call.preparing = await _ready(_Lease(reader_error=error))
            if settled:
                assert await call.settle_stale_successor() is True and not call.renewing
            else:
                with pytest.raises(RealtimeSetupError):
                    await call.settle_stale_successor()
    asyncio.run(exercise())


def test_a_loss_during_a_settlement_await_keeps_its_recovery(host_world):
    """The incumbent drops while a stale successor closes, or while a refused catalogue rolls back (EDGEREV1 Neon F3):
    the loss owns the transition, so the resume it asked for survives; without a loss the settlement proceeds."""
    from ouroboros.contracts.realtime import RealtimeSetupError
    host = host_world.host

    async def exercise():
        for drop in (True, False):
            call = _call(host)
            call.failed_preparation_revision, call.release_first, call.renewing = host._history_version, True, True
            call.preparing = await _ready(_Lease(on_close=(lambda: call.lost_connection(resuming=True)) if drop else None))
            assert await call.settle_stale_successor() is True
            assert (call.renewing, call.resume) == ((True, True) if drop else (False, False)), drop

            call = _call(host)

            async def rollback(rejected, delivered, revision, call=call, drop=drop):
                if drop:
                    call.lost_connection(resuming=True)
            host.restore_serving_catalog = rollback
            call.renewing = True
            host.state["refit"] = True

            async def refused():
                error = RealtimeSetupError("context_capacity", "synthetic refusal")
                error.source_revision, error.proposed_schemas = host._history_version, list(host.schemas)
                raise error
            call.preparing = asyncio.create_task(refused())
            await asyncio.gather(call.preparing, return_exceptions=True)
            await call.check_preparation()
            assert (call.renewing, call.resume, bool(host.state.get("refit"))) == (
                (True, True, True) if drop else (False, False, False)), drop
            host.state.pop("refit", None)
    asyncio.run(exercise())


def test_a_late_candidate_refusal_after_a_real_loss_leaves_one_fresh_fit(host_world, monkeypatch):
    """A candidate still fitting when the serving connection is lost refuses afterwards: the loss already owns the call,
    so the current history gets one sequential fit and the call goes on (EDGEREV1 Astra 2)."""
    from ouroboros.contracts.realtime import RealtimeSetupError

    async def exercise():
        async with stack(host_world, monkeypatch, "openai") as run:
            old = run.wire
            release, started = threading.Event(), threading.Event()

            async def late_refusal(options):
                version = run.host._history_version
                started.set()
                while not release.is_set():
                    await asyncio.sleep(.01)
                error = RealtimeSetupError("context_capacity", "synthetic stale candidate estimate")
                error.source_revision = version
                raise error
            monkeypatch.setattr(run.host, "prepare_session", late_refusal)
            try:
                await request(run)
                await run.wait(started.is_set, 20)
                await old.websocket.close(code=1012, reason="synthetic incumbent loss")
                await run.wait(lambda: run.call.provider_closed and run.call.preparing is None, 30)
            finally:
                release.set()
            await run.wait(lambda: run.running.done() or (run.host.connection_number >= 2 and run.call.connected.is_set()), 30)
            assert len(run.provider.connections) == 2 and not run.running.done()
        assert run.result[1].get("reason_code") == "finished", run.result
    asyncio.run(exercise())



@pytest.mark.parametrize('refit', ['unsent-in-time', 'unsent-expired', 'after-open', 'manifest-io', 'manifest-timeout'])
def test_an_ahead_refit_keeps_the_wait_only_until_its_attempt_reaches_transport(host_world, monkeypatch, refit):
    """The driver taking a pending ahead fit sequentially keeps its original window only if nothing opened."""
    import time
    from types import SimpleNamespace

    from ouroboros import config, live_connections, live_context_view, live_usage, observability
    from ouroboros.contracts.realtime import RealtimeSetupError
    from ouroboros.usage_ledger import UsageLockUnavailable
    from skills.live_conversation.call_setup import session_options

    host, clock = host_world.host, [0.0]
    connection = live_connections.PreparedConnection
    fit, adopt = connection._fit, connection._adopt
    heard, budget = live_context_view.opening_still_heard, live_usage.check_live_budget
    manifest_error = {'manifest-io': OSError, 'manifest-timeout': asyncio.TimeoutError}.get(refit)
    manifest = observability.write_call_manifest
    candidate_started, finish_manifest = threading.Event(), threading.Event()
    blocked, consumed = [], []
    monkeypatch.setattr(config, 'get_task_idle_timeout_sec', lambda: 1)
    monkeypatch.setattr(live_connections, 'time', SimpleNamespace(monotonic=lambda: clock[0], time=time.time))

    def contended(**kwargs):
        # The manifest precedes the last check; its test needs contention at the first check instead.
        if not blocked and (host._connection_sequence == 2 or manifest_error and candidate_started.is_set()):
            blocked.append(True)
            error = UsageLockUnavailable('synthetic unavailable read before send', reason='contention')
            error.rollback_confirmed = True
            raise error
        return budget(**kwargs)

    async def refitted(lease, *args, **kwargs):
        await fit(lease, *args, **kwargs)
        if lease.view.connection_number == 3:  # time passes inside the sequential refit, not in a later poll
            clock[0] = .5 if refit == 'unsent-in-time' else 2.0

    async def exercise():
        stale_reached, release = asyncio.Event(), asyncio.Event()
        loop = asyncio.get_running_loop()
        call = _call(host)
        options = session_options(host)

        def write_manifest(root, *, call_id, **kwargs):
            if manifest_error and call_id == f'call-{host.turn.spec.call_id}-2':
                assert blocked == [True]  # the admitted fit has already retried the temporary budget conflict
                loop.call_soon_threadsafe(stale_reached.set)
                assert finish_manifest.wait(20), 'test did not release the candidate manifest write'
                raise manifest_error('synthetic failure writing the unopened candidate manifest')
            return manifest(root, call_id=call_id, **kwargs)

        async def stale_link(view):
            if view.connection_number == 2 and refit != 'after-open':
                stale_reached.set()
                await release.wait()
                raise RealtimeSetupError('prepared_stale', 'synthetic revocation of a sealed source before send')
            await heard(view)

        async def stale_on_adopt(lease):
            if lease.ahead and refit == 'after-open':
                assert lease.session.opened
                raise RealtimeSetupError('prepared_stale', 'synthetic changed prefix during adoption')
            await adopt(lease)

        async def serving(session):
            call.session = session
            candidate_started.set()
            call.request_renewal()
            assert call.preparing is not None
            if refit == 'after-open':
                assert await asyncio.wait_for(asyncio.shield(call.preparing), 25) is not None
            else:
                await asyncio.wait_for(stale_reached.wait(), 25)
            return ''  # the incumbent is gone; connections() now owns the pending candidate

        async def consuming(session):
            assert session.opened
            consumed.append(host.connection_number)

        monkeypatch.setattr(connection, '_fit', refitted)
        monkeypatch.setattr(connection, '_adopt', stale_on_adopt)
        monkeypatch.setattr(live_context_view, 'opening_still_heard', stale_link)
        monkeypatch.setattr(live_usage, 'check_live_budget', contended)
        monkeypatch.setattr(observability, 'write_call_manifest', write_manifest)
        monkeypatch.setattr(call, 'consume', consuming)
        try:
            await host.session(serving, options)
            if manifest_error:
                [incumbent] = [session for session in host_world.sessions if session.opened]
                assert incumbent.closed  # the manifest failure comes after the incumbent retired
            release.set()
            finish_manifest.set()
            if refit == 'unsent-expired' or manifest_error:
                with pytest.raises(live_connections.OpeningBudgetExpired):
                    await call.connections()
                assert clock[0] == 2.0 and not consumed
                assert sum(session.opened for session in host_world.sessions) == 1
                await host.session(consuming, options)  # no residue on a separate opening by the same caller
                assert consumed == [4]
            else:
                await call.connections()
                assert consumed == [3]
            assert blocked == [True]
            opened = [session for session in host_world.sessions if session.opened]
            assert len(opened) == (3 if refit == 'after-open' else 2)
        finally:
            release.set()
            finish_manifest.set()
            await call.close_preparation()
            await asyncio.gather(*host._connection_tasks, return_exceptions=True)
        assert all(session.closed for session in opened)

    asyncio.run(asyncio.wait_for(exercise(), 45))


@pytest.mark.parametrize("transcript_done", [False, True], ids=["cut-before-its-transcript", "transcript-closed"])
def test_an_incomplete_openai_answer_closes_its_partial_caption_and_frees_the_connection(providers, transcript_done):
    """An output limit or a filter cuts an answer before its transcript closed (EDGEREV1 Carbon F3, Neon F4): the partial
    words become its final caption now and the connection is ready for the next turn; an answer whose transcript
    already closed gets no second caption."""
    session, wire = make(providers, "openai")

    async def exercise():
        await session.open()
        await session.receive()
        events = [{"type": "response.created", "response": {"id": "part"}},
                  {"type": "response.output_audio_transcript.delta", "item_id": "audio", "response_id": "part",
                   "delta": "A sentence cut"}]
        if transcript_done:
            events.append({"type": "response.output_audio_transcript.done", "item_id": "audio", "response_id": "part",
                           "transcript": "A sentence cut"})
        events.append({"type": "response.done", "response": {"id": "part", "status": "incomplete", "status_details": {
            "reason": "max_output_tokens"}, "usage": {"input_tokens": 33}, "output": []}})
        for event in events:
            wire.put(event)
        batches = [await session.receive() for _ in events]
        finals = [e.data["text"] for batch in batches for e in batch if e.kind == "caption" and e.data["final"]]
        cut = [bool(e.data.get("incomplete")) for batch in batches for e in batch if e.kind == "caption" and e.data["final"]]
        assert cut == [not transcript_done], cut  # a synthesized partial keeps its incomplete mark (EDGEREV2 Astra 3.7)
        receipts = [e for batch in batches for e in batch if e.kind == "response_done"]
        assert finals == ["A sentence cut"] and len(receipts) == 1 and session.renewal_ready, (finals, receipts)
        await session.close()
    asyncio.run(exercise())


def test_a_failed_openai_answer_writes_nothing_more_on_its_connection(providers):
    """A failed answer ends the connection: its receipt and safe reason reach the host before any further write, and
    an offer that was waiting asks no new response (EDGEREV1 Astra 5)."""
    from ouroboros.contracts.live_conversation import Audio, Respond
    session, wire = make(providers, "openai")

    async def exercise():
        await session.open()
        await session.receive()
        wire.put({"type": "response.created", "response": {"id": "existing"}})
        await session.receive()
        await session.send(Respond("An offer waiting for this answer."))
        before = sum(e.get("type") == "response.create" for e in wire.sent)
        wire.put({"type": "response.done", "response": {"id": "existing", "status": "failed", "status_details": {
            "error": {"code": "synthetic_failed"}}, "output": [], "usage": {"input_tokens": 77}}})
        ended = await session.receive()
        after = sum(e.get("type") == "response.create" for e in wire.sent)
        written = len(wire.sent)
        await session.send(Audio(bytes(960), 24000))  # the microphone still runs until the host ends the call
        await session.close()
        assert after == before and [e.kind for e in ended] == ["response_done", "closed"]
        assert len(wire.sent) == written, "nothing more is written on a connection whose answer failed (EDGEREV2 3.7)"
    asyncio.run(exercise())


@pytest.mark.parametrize("second", ["written-too", "still-owed"])
def test_each_earlier_batch_fact_retires_only_its_own_ids_from_a_shared_pointer(host_world, second):
    """Two earlier-connection batches share one answer pointer (EDGEREV1 Carbon F4, Neon F7). Written as host facts, both
    retire it: no pointer to "the fitted history" survives them; one still owed keeps the pointer with its own id. The
    fact asks for an answer, so the call is not quiet until it comes."""
    from types import SimpleNamespace
    from skills.live_conversation.driver import _Call, _EarlierBatch

    async def exercise():
        call = _Call(host_world.host)
        sent = []

        async def send(command):
            sent.append(command)
        call.session = SimpleNamespace(send=send, renewal_ready=True, selected=SimpleNamespace(tools_json="[]"))
        call.conversation = 2
        call.connected.set()
        pointer = call.offer_tool_answer(["c1"])
        assert call.offer_tool_answer(["c2"]) is pointer
        batches = [(_EarlierBatch(({"role": "tool", "tool_call_id": cid, "content": "result " + cid},), (), (),
                                  ({"id": cid, "function": {"name": "tool_" + cid, "arguments": "{}"}},)), [pointer])
                   for cid in ("c1", "c2")]
        call.deferred_tool_outputs.extend(batches if second == "written-too" else batches[:1])
        await call.release_serving()
        assert all(command.respond for command in sent) and call.response_open
        if second == "written-too":
            assert len(sent) == 2 and pointer not in call.pending_offers
        else:
            assert len(sent) == 1 and pointer in call.pending_offers and pointer["_tool_answer"] == ["c2"]
    asyncio.run(exercise())


@pytest.mark.parametrize("mixed", [False, True], ids=["only-current", "old-and-current"])
def test_a_current_call_is_answered_natively_even_queued_behind_an_earlier_ones(providers, mixed):
    """The call-wide tool worker can drain an earlier conversation's call together with the current one's (EDGEREV1
    Astra 4): each runs once, the current one gets its native result, and only the earlier one becomes a host fact."""
    from skills.live_conversation.driver import _Call
    from tests.test_live_conversation_driver import Host, Batch

    async def exercise():
        host = Host()
        call = _Call(host)
        call.conversation = 2
        session, wire = make(providers, "openai")
        await session.open()
        await session.receive()
        call.session = session
        call.connected.set()
        call.delivered_catalog = ()
        ids = ["earlier", "current"] if mixed else ["current"]
        ran = []

        async def run(calls):
            ran.extend(c["id"] for c in calls)
            return Batch([{"role": "tool", "tool_call_id": c["id"], "content": "result-for-" + c["id"]} for c in calls])
        host.tool_batch = run
        call.failed_preparation_revision = 0
        for cid in ids:
            if cid == "current":
                session.convert({"type": "response.done", "response": {"id": "tool-req", "status": "completed",
                    "output": [{"type": "function_call", "call_id": cid, "name": "quick_tool", "arguments": "{}"}]}})
            call.issued[cid] = (1 if cid == "earlier" else 2, 0)
            call.tool_queue.put_nowait({"id": cid, "type": "function", "function": {"name": "quick_tool", "arguments": "{}"}})
        worker = asyncio.create_task(call.tools())
        try:
            await asyncio.wait_for(call.tool_queue.join(), 10)
            await call.release_serving()
            await drain(session, wire)  # the engine acknowledges the fact's items; the queued native result follows them
            outputs = [e["item"]["call_id"] for e in wire.sent if e.get("item", {}).get("type") == "function_call_output"]
            facts = sum("this connection never issued it" in str(e) for e in wire.sent)
            assert sorted(ran) == sorted(ids) and outputs == ["current"] and facts == int(mixed)
            assert not session.waiting_tools
        finally:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
            await session.close()
    asyncio.run(exercise())


@pytest.mark.parametrize("order,expected,accounting_expired", [
    ("answer-before-seal", 2, False), ("answer-after-seal", 3, False),
    pytest.param("answer-before-seal", 2, True, id="expired-unsent-lease"),
])
def test_a_promised_catalogue_is_asked_again_after_the_next_answer_and_told_once(
    host_world, monkeypatch, order, expected, accounting_expired,
):
    """Gemini cannot change a live session's declarations, so enable_tools asks a fresh connection. Transport failure
    or expiry of an unopened lease leaves the incumbent serving. The mind is told once; until an answer completes the
    same structure keeps its latch. After the next completed answer, the host asks again and the new connection carries
    the tool. The engine stays silent after the delivered result:
    any completed answer earns the retry, so a spoken reply there raced the first check. When a later answer lands after
    the second candidate's seal (held on purpose), Gemini cannot catch the model's own answer up, so a fresh fit carries
    it (E3: three attempts); otherwise the second candidate is adopted (two)."""
    from ouroboros.live_connections import OpeningBudgetExpired

    later = "A later Gemini answer, after the second candidate's seal."

    async def exercise():
        async with stack(host_world, monkeypatch, "gemini") as run:
            first = run.wire
            original, attempts, reply = run.host.prepare_session, [], first.answer
            sealed, adopt = threading.Event(), threading.Event()

            async def fail_once(options):
                attempts.append(1)
                if len(attempts) == 1:
                    if accounting_expired:
                        error = OpeningBudgetExpired()
                        error.incumbent_checked = True  # the host already rechecked the serving socket
                        raise error
                    raise OSError("synthetic failed candidate open")
                lease = await original(options)
                if order == "answer-after-seal" and len(attempts) == 2:
                    sealed.set()
                    while not adopt.is_set():
                        await asyncio.sleep(.01)  # ready only once the later answer is a row
                return lease
            monkeypatch.setattr(run.host, "prepare_session", fail_once)

            def silent():  # the engine ends its turn after the delivered result without speaking
                first.answer = reply
                first.put({'serverContent': {'turnComplete': True}, 'usageMetadata': first.usage()})
            first.answer = silent
            first.tool("ask-reader", "enable_tools", {"tools": "read_file"})
            needle = "fresh connection that would carry"
            await run.wait(lambda: any(needle in str(e) for e in first.sent) and first.answer is reply, 25)
            await run.quiet()
            await asyncio.sleep(.3)  # quiet, the retry owed after an answer pending: the peers worker revisits the latch
            assert len(attempts) == 1, "no answer completed: no new preparation yet"
            run.provider.script.append(("say", "Another Gemini answer on the incumbent."))
            await run.owner_says("What did you learn from the last answer?")
            if order == "answer-after-seal":
                await run.wait(sealed.is_set, 45)
                run.provider.script.append(("say", later))
                first.input_start("later-owner")  # on the serving socket: the sealed candidate's waits for handoff
                await run.wait(lambda: run.call.input_open, 45)
                first.input_end("later-owner", "And one more thing?")
                await run.wait(lambda: any(later in str(row.get("content")) for row in run.host.messages), 45)
                adopt.set()
            await run.wait(lambda: run.host.connection_number >= 2, 45)
            await run.quiet()
            held = [s["function"]["name"] for s in run.call.serving_catalog()]
            told = sum(needle in str(row.get("content")) for row in run.host.messages)
            assert (len(attempts), "read_file" in held, told) == (expected, True, 1), (len(attempts), held, told)
    asyncio.run(exercise())


def test_the_public_range_fallback_still_promises_a_fitting_range(host_world):
    """LiveHost.tool_result_fallback's public contract is a fitting range (EDGEREV1 Opus F-B, Astra 7): an external
    feature gets none when the range does not fit; only the bundled driver's serving policy takes it past the estimate."""
    from ouroboros.live_context_view import fallback_call_tool_results
    host = host_world.host
    result = {"tool_call_id": "result", "fn_name": "list_available_tools", "result": "whole-source-" * 200}
    view = {"result_source_ref": {"path": "state/tool_result_sources/example.txt"},
            "result_source_view": {"omitted_ranges": [[20, 2000]], "facts": {}}, "result_partial": True}
    host._tool_delivery_fallbacks = {"result": (result, view)}
    rows = [{"role": "tool", "tool_call_id": "result", "content": result["result"]}]
    # The development branch's public range when it fits, with or without a reader (its text says none is loaded).
    assert fallback_call_tool_results(host, rows, host.schemas) is not None, "EDGEREV3 Opus R2, Astra 3.6"
    host._held_input = 10 ** 8
    schemas = [*host.schemas, {"type": "function", "function": {"name": "read_file"}}]  # a reader for the range
    assert fallback_call_tool_results(host, rows, schemas) is None
    host.state["serving_policy"] = True
    assert fallback_call_tool_results(host, rows, schemas) is not None
    assert fallback_call_tool_results(host, rows, host.schemas) is None, "no reader: the whole goes (EDGEREV2 3.8)"


@pytest.mark.parametrize("source_saved", [True, False], ids=["source-saved", "source-unavailable"])
def test_a_chosen_read_stays_whole_and_an_unaddressable_range_is_never_the_only_delivery(host_world, monkeypatch,
                                                                                        source_saved):
    """A chosen read and a large unasked result in one batch past the serving estimate (EDGEREV1 Neon F10b, Astra 7):
    the chosen read stays whole; the unasked one gets a range only when its whole text has a saved address, and is
    otherwise delivered whole."""
    from dataclasses import replace
    from ouroboros import tool_result_delivery
    from ouroboros.live_context_view import _call_tool_row, fallback_call_tool_results, project_call_tool_results
    from tests._tool_result_delivery_shared import result_row as _row
    host = host_world.host
    host.model = replace(host.model, facts=replace(host.model.facts, conversation_window_tokens=50000,
                                                 working_reserve_tokens=10000, basis="provider"))
    host.state["serving_policy"] = True
    host._held_input = 49900
    host._history_at_receipt = host._history_estimate()
    host._serving_history_at_receipt = host._serving_history_estimate()
    if not source_saved:
        monkeypatch.setattr(tool_result_delivery, "persist_result_source", lambda *a, **k: {})
    chosen = _row("asked", "read_file", "EXACT CHOSEN READ " * 350, args={"path": "selected", "max_lines": 256})
    unasked = _row("unasked", "run_command", "LARGE UNASKED SOURCE " * 8500, args={"cmd": ["tool"]})

    def full_fit(rows, tools):
        return {"measurement_density": 1., "measurement_basis": "provider", "response_reserve_tokens": 10000,
                "target_total_tokens": 50000, "capacity_total_tokens": 50000, "estimated_input_tokens": 49900}
    out = project_call_tool_results(host, host.ctx, [chosen, unasked], host.messages, host.schemas, full_fit, {})
    rows = [_call_tool_row(r, r) for r in out]
    sent = fallback_call_tool_results(host, rows, [*host.schemas, {"type": "function", "function": {"name": "read_file"}}]) or rows
    assert out == [chosen, unasked] and chosen["result"] in sent[0]["content"]
    assert (unasked["result"] in sent[1]["content"]) is not source_saved


@pytest.mark.parametrize("access", ["granted", "save-failed", "artifact-denied", "short-read"])
def test_serving_fallback_offers_only_a_recoverable_typed_file_range(
        host_world, monkeypatch, access):
    """A plain typed file read can fall back to a saved range without changing the canonical result."""
    from dataclasses import replace

    from ouroboros import artifacts, tool_result_delivery
    from ouroboros.live_context_view import _call_tool_row, fallback_call_tool_results, project_call_tool_results
    from ouroboros.tools.core_file_tools import display_source_segments
    from tests._tool_result_delivery_shared import read_ceiling, result_row

    host = host_world.host
    host.model = replace(host.model, facts=replace(
        host.model.facts, conversation_window_tokens=50_000,
        working_reserve_tokens=10_000, basis="provider"))
    host.state["serving_policy"] = True
    host._held_input = 49_900
    host._history_at_receipt = host._history_estimate()
    host._serving_history_at_receipt = host._serving_history_estimate()

    middle = "NANO-S3-LIVE-MIDDLE-é"
    path = host.ctx.active_repo_dir() / "nano-s3-live-scene.txt"
    path.write_bytes(("ordinary café line " * 4 + "\r\n").encode() * 200
                     + (middle + "\r\n").encode()
                     + ("ordinary café line " * 4 + "\r\n").encode() * 200)
    args = {"root": "active_workspace", "path": path.name}
    typed = host.tools.execute_result("read_file", args)
    full = typed.text
    read_view = typed.meta["read_view"]
    assert typed.status == "ok" and read_view["opened_root"] == "active_workspace"
    assert read_view["target"] == str(path.resolve()) and middle in full

    roots = ("active_workspace",) if access == "artifact-denied" else ("active_workspace", "artifact_store")
    bindings = (("max_chars", 71),) if access == "short-read" else ()
    monkeypatch.setattr(host.ctx, "task_contract",
                        {"capability_ceiling": read_ceiling(bindings=bindings, roots=roots)})
    if access == "save-failed":
        monkeypatch.setattr(tool_result_delivery, "persist_result_source", lambda *a, **k: {})

    chosen = result_row("asked", "read_file", "EXACT CHOSEN READ " * 350,
                        args={"path": "selected", "max_lines": 256})
    page = result_row("unasked", "read_file", full, args=args, typed=typed)
    results = [chosen, page]

    def full_fit(rows, tools):
        return {"measurement_density": 1., "measurement_basis": "provider", "response_reserve_tokens": 10_000,
                "target_total_tokens": 50_000, "capacity_total_tokens": 50_000, "estimated_input_tokens": 49_900}

    out = project_call_tool_results(host, host.ctx, results, host.messages, host.schemas, full_fit, {})
    assert out == results and out[1]["result"] == full and "result_partial" not in out[1]
    rows = [_call_tool_row(r, r) for r in out]
    host.messages.extend(rows)
    without_reader = [s for s in host.schemas if s["function"]["name"] != "read_file"]
    reader = next(s for s in host.tools.schemas() if s["function"]["name"] == "read_file")
    assert fallback_call_tool_results(host, rows, without_reader) is None
    sent = fallback_call_tool_results(host, rows, [*without_reader, reader])
    assert host.messages[-2:] == rows and rows[1]["content"] == full

    if access != "granted":
        assert sent is None  # without the exact omitted span, serve the only complete version
        return

    assert sent is not None and sent[0] == rows[0]
    wire = sent[1]["content"]
    assert wire.startswith(tool_result_delivery.PAGE_CUT_NOTICE)
    assert middle not in wire
    view, ref = (
        json.loads(next(line[len(marker):] for line in wire.splitlines() if line.startswith(marker)))
        for marker in (tool_result_delivery.RESULT_VIEW_MARKER, tool_result_delivery.FULL_SOURCE_MARKER)
    )
    (lo, hi), = view["omitted_ranges"]
    assert view["complete_chars"] == len(full) and middle in full[lo:hi]
    assert view["complete_sha256"] == ref["sha256"]
    assert artifacts.read_actor_source_bytes(
        host.ctx.drive_root, artifacts.task_id_for_artifacts(host.ctx), ref) == full.encode()

    assert ref["read"]["arguments"]["path"] == view["read_omitted"]["path"] == ref["path"]
    omitted = dict(view["read_omitted"])
    recovered = host.tools.execute_result(omitted.pop("tool"), omitted)
    extent = host.ctx.last_read_view
    assert recovered.status == "ok"
    assert (extent["source_start_char"], extent["source_end_char"]) == (lo, hi)
    segments = display_source_segments(extent, recovered.text)
    assert segments and "".join(recovered.text[a:b] for a, b, _ in segments) == full[lo:hi]


@pytest.mark.parametrize("engine", ["openai", "gemini", "grok"])
@pytest.mark.parametrize("status", ["completed", "incomplete"])
def test_the_beyond_window_fact_claims_only_what_the_host_did_and_the_engine_reported(host_world, engine, status):
    """Past its declared window (EDGEREV1 Opus F-C, Neon F10c, Astra 8): the fact names the receipt that crossed it
    (a completed answer only when it was one), says what the host did since this connection opened, never that nothing
    was cut, since Gemini's own compression starts at its trigger and no engine reports what it keeps. On Grok, which now
    serves past its window (03.12.2026), the crossing is the host's own text estimate, which counts no audio."""
    from dataclasses import replace
    from ouroboros.live_context_view import beyond_window_fact, record_response_context
    host = host_world.host
    window = {"openai": 290_666, "gemini": 118_000, "grok": 80_000}[engine]
    if engine == "grok":
        host.model = replace(host.model, facts=replace(host.model.facts, basis="estimator", acceptance_can_raise=False,
                                                     conversation_window_tokens=window))
        host._held_input, host._held_status = window, status
        assert beyond_window_fact(host) is None, "equality is inside the window"
        host._held_input = window + 1000
    else:
        host.model = replace(host.model, facts=replace(host.model.facts, basis="provider", acceptance_can_raise=True,
                                                     conversation_window_tokens=window))
        record_response_context(host, "receipt", {"text_input_tokens": window + 1000}, {"input_tokens": window + 1000},
                                status)
    fact = beyond_window_fact(host)
    assert fact and f"{window + 1000:,}" in fact and "Nothing was cut" not in fact
    assert "removed nothing" not in fact, fact  # a replaced frame is a real removal the fact must not deny (3.10)
    # Its origin and purpose, in the mind's own voice; nothing about what the person asked (EDGEREV E1 Astra 4, Opus F5).
    assert fact.startswith("A host fact for my own planning: ") and "the person" not in fact, fact
    receipt = "a completed answer's receipt" if status == "completed" else "an answer receipt (incomplete)"
    unit = ("units of the host's own estimate (it counts no audio)" if engine == "grok"
            else "tokens by the engine's own count")
    assert f"{window + 1000:,} {unit} on {receipt} that first crossed" in fact, fact
    # True after an earlier physical cut too, and of a transcript that may lack an unrecognised word (GROKMAX F7, Astra 4).
    assert ("Since this connection opened, the host has cut none of its history to fit that window; whether the engine "
            "still keeps the earliest words past its window, or compresses them, it does not report.") in fact, fact
    assert fact.endswith("This room's record keeps every recorded word and memory_read reads it. Folding my memory into "
                         "my own shorter tellings can help a fresh connection fit."), fact


def test_the_retry_latch_opens_for_what_a_fresh_fit_could_use_and_only_for_that(host_world):
    """After a refused or failed candidate (EDGEREV1 Astra 6, Neon F8, Carbon F5c, Opus F-E/O-2): a larger usable
    window, a newer owner turn that frees an answered older one, an applied authored view, or an answer completed while
    the candidate failed each count; a revision alone does not. An engine's one-shot renewal refused by the latch is
    kept for the next completed answer."""
    from ouroboros.context_budget import OWNER_WORDS_KIND, bound_host_row
    from ouroboros.context_window import WindowLimit, WindowRecord
    host = host_world.host

    def latched_call():
        call = _call(host)
        call.failed_preparation_revision, call.failed_preparation_snapshot = host._history_version, call.snapshot()
        return call

    host.messages[:] = [{"role": "system", "content": "system"}, {"role": "user", "content": "task"},
                        bound_host_row(OWNER_WORDS_KIND, "older owner " * 10000), {"role": "assistant", "content": "answered"}]
    host._context_changed()
    call = latched_call()
    host._context_changed()  # a new revision, the same structure
    assert call.request_renewal() is False
    host.messages.append(bound_host_row(OWNER_WORDS_KIND, "new explicit owner words"))
    host._context_changed()
    assert call.request_renewal() is not False, "a newer owner turn frees the answered older one for the cut"

    host._renewal_window = WindowRecord("route", input=WindowLimit(25000, "input", "accepted"), reserve=1000)
    call = latched_call()
    host._renewal_window = WindowRecord("route", input=WindowLimit(35000, "input", "accepted"), reserve=1000)
    assert call.request_renewal() is not False, "a raised window, no history edit"

    call = latched_call()
    host._views_applied = getattr(host, "_views_applied", 0) + 1
    assert call.request_renewal() is not False, "an applied authored view"

    call = latched_call()
    call.engine_renewal(False, 30)
    assert not call.renewing and host.state.pop("refit_after_answer", None) is True, "kept for the next answer"

    async def failed_while_answering():
        call = _call(host)
        call.preparing_snapshot = call.snapshot()
        host.messages.append({"role": "assistant", "content": "an answer completed while the candidate failed"})
        host._context_changed()

        async def no_route():
            raise OSError(65, "No route to host")
        call.renewing, call.preparing = True, asyncio.create_task(no_route())
        await asyncio.gather(call.preparing, return_exceptions=True)
        await call.check_preparation()
        call.release_first = False
        assert call.request_renewal() is False, "latched on the structure at settlement, not at the request"
    asyncio.run(failed_while_answering())


@pytest.mark.parametrize("cause", ["candidate-401", "candidate-429", "candidate-503", "shared-budget"])
def test_a_refused_open_of_one_more_connection_is_settled_and_a_spent_budget_still_ends(host_world, monkeypatch, cause):
    """HTTP 401, 429 or 503 on the successor's handshake is about that open (EDGEREV1 Grok 2, Neon F5, Carbon F5b,
    Astra 2; the owner's option A of 30.11 for the key):
    the serving connection keeps the call, the mind is told once, and owed words reach it once. Exhaustion of the
    shared spending limit is the call's own and still ends it."""
    from contextlib import asynccontextmanager
    from ouroboros import live_usage, realtime_session
    from ouroboros.usage_accounting import BudgetExceeded

    async def exercise():
        async with stack(host_world, monkeypatch, "openai") as run:
            incumbent = run.wire
            if cause == "shared-budget":
                def exhausted(**kwargs):
                    raise BudgetExceeded("synthetic shared spending limit")
                monkeypatch.setattr(live_usage, "check_live_budget", exhausted)
            else:
                status = int(cause.split("-")[1])

                class OpenerRefused(Exception):
                    status_code = status

                @asynccontextmanager
                async def refused_new_open(uri, *, headers):
                    raise OpenerRefused("synthetic new-connection handshake")
                    yield
                monkeypatch.setattr(realtime_session, "connect_provider", refused_new_open)
                await request(run)
            await run.wait(lambda: run.running.done() or run.call.failed_preparation_revision is not None, 40)
            serving = not run.running.done()
            marker = "A different open was declined. Can you hear me?"
            if serving:
                run.mail.put({"text": marker, "msg_id": "after-declined-open"})
                await run.wait(lambda: any(marker in str(row) for row in incumbent.sent) or run.running.done(), 25)
            copies = sum(marker in str(row) for row in incumbent.sent)
            told = sum("A fresh connection for this call could not open" in str(row.get("content"))
                       for row in run.host.messages)
        reason = run.result[1].get("reason_code")
        if cause == "shared-budget":
            assert (serving, reason) == (False, "budget_exhausted")
        else:
            assert (serving, copies, told, reason) == (True, 1, 1, "finished")
    asyncio.run(exercise())


@pytest.mark.parametrize("code", ["authentication", "rate_limit", "engine_unavailable", "input_refused",
                                  "provider_truncation", "session_mismatch", "item_mismatch", "item_order",
                                  "setup_mutated", "setup_response", "wire", "tool_identity", "audio_format"])
def test_a_typed_refusal_of_another_open_is_settled_only_while_the_incumbent_can_serve(host_world, code):
    """While the incumbent serves, the candidate's key, rate limit or outage is settled. Once it is lost or wedged, the
    compulsory open would meet the same refusal: the typed refusal ends the call instead of buying another attempt."""
    from ouroboros.contracts.realtime import RealtimeSetupError
    host = host_world.host

    async def exercise():
        for lost in (False, True):
            call = _call(host)
            call.renewing = True
            if lost:
                call.lost_connection(resuming=False)

            async def refuse():
                raise RealtimeSetupError(code, "synthetic refusal of one more open")
            call.preparing = asyncio.create_task(refuse())
            await asyncio.gather(call.preparing, return_exceptions=True)
            if lost:
                with pytest.raises(RealtimeSetupError) as error:
                    await call.check_preparation()
                assert error.value.code == code
            else:
                await call.check_preparation()
                assert call.preparing is None and not call.renewing
    asyncio.run(exercise())


@pytest.mark.parametrize("ended", [False, True], ids=["no-end", "owner-ended"])
def test_the_owners_end_is_read_before_a_failed_candidate(host_world, ended):
    """End accepted while a candidate fails (EDGEREV2 Neon F3, Astra 3.4): the peers worker returns, nothing is told
    after End, no refusal speaks for the call and nothing new opens. Without End the refusal keeps its own path."""
    from ouroboros.contracts.realtime import RealtimeSetupError
    from types import SimpleNamespace
    from skills.live_conversation.driver import _Call
    from tests.test_live_conversation_driver import Host, until
    host = host_world.host

    async def exercise():
        for lost in (False, True):
            call = _call(host)
            call.renewing = True
            if lost:
                call.lost_connection(resuming=False)
            facts = len(host.messages)

            async def refuse():
                raise RealtimeSetupError("authentication", "synthetic refusal of one more open")
            call.preparing = asyncio.create_task(refuse())
            await asyncio.gather(call.preparing, return_exceptions=True)
            call.hub = SimpleNamespace(closed=False, ended_by_owner=ended, ended_by_ouroboros=False)
            if ended or not lost:
                await asyncio.wait_for(call.peers() if ended else call.check_preparation(), 5)
            else:
                with pytest.raises(RealtimeSetupError):
                    await call.check_preparation()
            assert (len(host.messages) - facts) == (0 if ended or lost else 1), (ended, lost)

        stub = Host()
        call = _Call(stub)

        async def late_capacity():
            await asyncio.sleep(0)
            stub.hub.ended_by_owner = ended  # the owner's End arrives while the old candidate is awaited
            raise RealtimeSetupError("context_capacity", "synthetic late refusal")
        call.preparing = asyncio.create_task(late_capacity())
        task = asyncio.create_task(call.connections())
        if ended:
            await asyncio.wait_for(task, 5)
            assert not stub.sessions, "nothing new opens after End"
        else:
            await until(lambda: stub.sessions)
            stub.hub.ended_by_owner = True
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    asyncio.run(exercise())


@pytest.mark.parametrize("wedged", [False, True], ids=["serving", "wedged"])
def test_a_ready_candidates_reader_refusal_follows_the_same_rule_and_keeps_its_code(host_world, wedged):
    """What a ready candidate's waiting reader read is judged like a failed open (EDGEREV2 Neon F2, Astra 3.5): settled
    with its code while the incumbent serves (the key refusal is told once), and with an incumbent that cannot serve
    its typed refusal ends the call instead of a doomed sequential open."""
    from ouroboros.contracts.realtime import RealtimeSetupError
    host = host_world.host

    async def exercise():
        call = _call(host, wedged=wedged)
        call.renewing = True
        call.preparing = await _ready(_Lease(reader_error=RealtimeSetupError("authentication", "synthetic key refusal")))
        before = len(host.messages)
        if wedged:
            with pytest.raises(RealtimeSetupError) as error:
                await call.settle_stale_successor()
            assert error.value.code == "authentication"
        else:
            assert await call.settle_stale_successor() is True and not call.renewing
            assert len(host.messages) - before == 1, "the reader's code reached the settlement"
    asyncio.run(exercise())


def test_a_settlement_latches_after_its_fact_is_recorded_and_a_cancelled_fact_is_told_again(host_world):
    """The fact a settlement records is part of the structure it latches (EDGEREV2 Carbon F2, Neon F5): on a host judged
    by revision the recorded fact no longer unlatches it at once. A record cancelled midway marks nothing told, so the
    next settlement in the same conversation tells it; a loss during the record owns the transition."""
    host = host_world.host

    async def exercise():
        call = _call(host)
        call.snapshot = lambda: None  # a host without a structural snapshot: the revision is the judge
        await call.settle_candidate("rate_limit")
        call.release_first = False  # its delivery pass has run
        assert call.request_renewal() is False, "the recorded fact did not unlatch it"

        call = _call(host)
        entered, release = asyncio.Event(), asyncio.Event()
        record = host.record_fact

        async def held(text):
            entered.set()
            await release.wait()
            await record(text)
        host.record_fact = held
        settling = asyncio.create_task(call.settle_candidate("engine_unavailable"))
        await entered.wait()
        settling.cancel()
        await asyncio.gather(settling, return_exceptions=True)
        assert not call.told_refusals, "a cancelled fact is not marked told"
        release.set()
        host.record_fact = record
        before = len(host.messages)
        await call.settle_candidate("engine_unavailable")
        assert len(host.messages) - before == 1 and call.told_refusals

        call = _call(host)

        async def lost_meanwhile(text):
            call.lost_connection(resuming=True)
            await record(text)
        host.record_fact = lost_meanwhile
        call.delivery_due.clear()
        await call.settle_candidate("authentication")
        host.record_fact = record
        assert (call.renewing, call.resume) == (True, True) and not call.release_first
    asyncio.run(exercise())


@pytest.mark.parametrize('order', ['during-record', 'after-record'])
def test_an_expired_unopened_replacement_does_not_expire_a_new_native_resume(host_world, monkeypatch, order):
    """The incumbent can take a new GoAway while recording the refusal of its earlier fresh replacement."""
    import time
    from types import SimpleNamespace

    from ouroboros import config, live_connections, live_usage
    from ouroboros.usage_ledger import UsageLockUnavailable

    clock, expired = [0.0], None
    budget = live_usage.check_live_budget
    monkeypatch.setattr(config, 'get_task_idle_timeout_sec', lambda: 1)
    monkeypatch.setattr(live_connections, 'time', SimpleNamespace(monotonic=lambda: clock[0], time=time.time))

    def delayed_read(**kwargs):
        nonlocal expired
        _, wait = live_connections.OPENING_CHECK.get() or (None, None)
        if wait is not None and wait.successor and expired is None:
            expired = wait
            error = UsageLockUnavailable('synthetic rolled-back spending read', reason='contention')
            error.rollback_confirmed = True
            raise error
        result = budget(**kwargs)
        if wait is not None and wait is expired:
            clock[0] = 2.0  # the real successful probe returns after the first attempt's window
        return result

    monkeypatch.setattr(live_usage, 'check_live_budget', delayed_read)

    async def exercise():
        recording, release, recorded = (threading.Event() for _ in range(3))
        async with stack(host_world, monkeypatch, 'gemini') as run:
            host, call, first = run.host, run.call, run.wire
            record = host.record_fact
            refusal = call.settle_candidate.__func__.__globals__['TOLD_REFUSALS']['accounting_wait_expired']

            async def hold_refusal(text):
                if refusal not in text:
                    return await record(text)
                recording.set()
                while not release.is_set():
                    await asyncio.sleep(.01)
                await record(text)
                recorded.set()

            monkeypatch.setattr(host, 'record_fact', hold_refusal)
            try:
                await request(run)
                await run.wait(recording.is_set)
                assert expired.until == 1.0 and clock[0] == 2.0
                assert not call.renewing and not first.closed and run.provider.connections == [first]
                previous = host._renewal_number
                if order == 'after-record':
                    release.set()
                    await run.wait(recorded.is_set)
                handle = 'resume-after-expired-opening'
                first.put({'sessionResumptionUpdate': {'resumable': True, 'newHandle': handle}})
                first.put({'goAway': {'timeLeft': '30s'}})
                if order == 'during-record':
                    await run.wait(lambda: host._renewal_number == previous + 1 and call.renewing and call.resume)
                    assert not recorded.is_set() and not first.closed and run.provider.connections == [first]
            finally:
                release.set()
            await run.wait(lambda: host.connection_number == 2 and call.connected.is_set())
            await run.quiet()
            assert recorded.is_set() and len(run.provider.connections) == 2 and host._renewal_number == previous + 1
            assert call.connection_resumed and run.wire.sent[0]['setup']['sessionResumption'] == {'handle': handle}
        assert run.result[1]['reason_code'] == 'finished' and all(w.closed for w in run.provider.connections)

    asyncio.run(exercise())


def test_a_language_answer_still_within_its_wait_is_not_a_wedge(host_world):
    """An update written moments ago and not yet answered is an ordinary pending answer (EDGEREV2 Astra 3.5): a key
    refusal of one more open is settled while it waits; once its wait expired unanswered the incumbent cannot serve and
    the refusal ends the call."""
    from types import SimpleNamespace
    from ouroboros.contracts.realtime import RealtimeSetupError
    host = host_world.host

    async def exercise():
        for expired in (False, True):
            call = _call(host)
            call.session = SimpleNamespace(language_update_unanswered=True, selected=None)
            call.wedged = (call.session, None) if expired else None
            call.renewing = True

            async def refuse():
                raise RealtimeSetupError("authentication", "synthetic refusal of one more open")
            call.preparing = asyncio.create_task(refuse())
            await asyncio.gather(call.preparing, return_exceptions=True)
            if expired:
                with pytest.raises(RealtimeSetupError):
                    await call.check_preparation()
            else:
                await call.check_preparation()
                assert not call.renewing and call.preparing is None
    asyncio.run(exercise())


@pytest.mark.parametrize("dead", [False, True], ids=["adoptable", "reader-died"])
def test_only_an_adoptable_candidates_tail_is_measured(host_world, dead):
    """A candidate whose waiting reader already failed is judged at once, with no wire measurement of a tail it will
    never write (EDGEREV2 Neon F4); an otherwise adoptable one's unmeasured tail is measured before the incumbent retires."""
    from ouroboros.contracts.realtime import RealtimeSetupError
    from skills.live_conversation.call_setup import session_options
    host = host_world.host

    class Unmeasured(_Lease):
        measured = 0

        def catch_up(self):
            return True if self.measured else None

        def stale(self):
            return self.reader is not None and self.reader.task.done()

        async def measure_catch_up(self):
            self.measured += 1

    async def exercise():
        call = _call(host)
        call.renewing = True
        lease = Unmeasured(reader_error=RealtimeSetupError("budget_exhausted", "shared limit") if dead else None)
        call.preparing = await _ready(lease)
        call.preparing_options = session_options(host, "")
        if dead:
            with pytest.raises(RealtimeSetupError):
                await call.settle_stale_successor()
        else:
            assert await call.settle_stale_successor() is True
        assert lease.measured == int(not dead)
    asyncio.run(exercise())


def test_the_peers_worker_does_not_announce_a_switch_consume_may_still_refuse(host_world):
    """At the quiet commitment the peers worker hands the decision to consume, whose last check can still send it back
    to the incumbent (EDGEREV2 Neon F6): it says nothing to the page; "reconnecting" comes from consume once the switch
    is committed (tests/test_live_input_delivery.py observes that side)."""
    from skills.live_conversation.call_setup import session_options
    from ouroboros import call_protocol as cp
    host = host_world.host

    async def exercise():
        call = _call(host)
        call.session.renewal_ready = True
        states = []
        call.hub.send_state = lambda state, *a, **kw: states.append(state)
        call.quiet = lambda: True
        call.renewing = True
        call.preparing = await _ready(_Lease(stale=False))
        call.preparing_options = session_options(host, "")
        await asyncio.wait_for(call.peers(), 5)
        assert cp.STATE_RECONNECTING not in states, states
    asyncio.run(exercise())


def test_the_refused_open_fact_promises_no_ending(host_world):
    """When the serving connection ends the host opens another as usual, which may succeed after a rate limit or an
    outage (EDGEREV2 Opus N2): the fact says so and promises no ending."""
    host = host_world.host

    async def exercise():
        await _call(host).settle_candidate("rate_limit")
        told = str(host.messages[-1].get("content"))
        assert "opens another as usual" in told and "the call ends only when" not in told, told
    asyncio.run(exercise())


@pytest.mark.parametrize("error,code", [("typed", "rate_limit"), ("close", "1007"), ("route", None)])
def test_a_settled_candidates_code_reaches_its_cleanup_row(error, code):
    """The call goes on after a settled candidate, so its row is the only record of why the fresh connection failed
    (EDGEREV2 Opus N6): the host's own code or the engine's numeric close code, never the engine's text."""
    import json as _json
    from types import SimpleNamespace
    from websockets.exceptions import ConnectionClosedError
    from websockets.frames import Close
    from ouroboros.contracts.realtime import RealtimeSetupError
    from ouroboros.live_connections import PreparedConnection
    failure = {"typed": RealtimeSetupError("rate_limit", "engine words that stay out"),
               "close": ConnectionClosedError(Close(1007, "engine words that stay out"), None),
               "route": OSError(65, "No route to host")}[error]
    rows = []
    lease = object.__new__(PreparedConnection)
    lease._wire_retired = asyncio.Event()
    lease.host = SimpleNamespace(_connection_ledger=SimpleNamespace(failures={}))
    lease.connection, lease.view = {}, SimpleNamespace(connection_number=2, observe=lambda kind, raw: rows.append(raw))
    task = SimpleNamespace(cancelled=lambda: False, exception=lambda: failure)
    lease._cleanup_result(task)
    row = _json.loads(rows[0])
    assert row.get("code") == code and "engine words" not in rows[0], row


def test_a_wedge_belongs_to_the_update_whose_wait_expired(host_world):
    """A language update whose wait expired keeps the incumbent's switch compulsory; once its late echo arrived, a
    second, ordinary update still within its wait is not a wedge (EDGEREV3 Astra 3.2): a candidate's key refusal is
    settled then, and while the expired update is still outstanding it ends the call."""
    from types import SimpleNamespace
    from ouroboros.contracts.realtime import RealtimeSetupError
    host = host_world.host

    async def exercise():
        for second in (False, True):
            call = _call(host)
            expired = ("languages_1",)
            call.session = SimpleNamespace(language_update_unanswered=True, language_update=expired, selected=None)
            call.wedged = (call.session, expired)  # what take_languages records when its wait expires
            if second:  # the late echo arrived and a new update is pending within its own wait
                call.session.language_update = ("languages_2",)
            call.renewing = True

            async def refuse():
                raise RealtimeSetupError("authentication", "synthetic refusal of one more open")
            call.preparing = asyncio.create_task(refuse())
            await asyncio.gather(call.preparing, return_exceptions=True)
            if second:
                await call.check_preparation()
                assert not call.renewing and call.preparing is None
            else:
                with pytest.raises(RealtimeSetupError):
                    await call.check_preparation()
    asyncio.run(exercise())


@pytest.mark.parametrize("status", ["completed", "failed"])
def test_a_frame_waiting_at_the_write_lock_is_not_written_after_a_failed_answer(providers, status):
    """A frame that entered send while another operation held the adapter's write lock (EDGEREV3 Astra 3.4): after a
    completed answer it goes through; after a failed one, whose receipt the host already has, nothing is written."""
    from ouroboros.contracts.live_conversation import Video
    session, wire = make(providers, "openai")

    async def exercise():
        await session.open()
        await session.receive()
        wire.put({"type": "response.created", "response": {"id": "answer"}})
        await session.receive()
        await session.context_lock.acquire()  # another operation holds the write lock
        frame = asyncio.create_task(session.send(Video(b"synthetic frame", "image/jpeg", "primary")))
        await asyncio.sleep(0)
        wire.put({"type": "response.done", "response": {"id": "answer", "status": status, "output": [],
                  "status_details": {"error": {"code": "synthetic_failed"}}, "usage": {"input_tokens": 77}}})
        receipt = asyncio.create_task(session.receive())
        await asyncio.sleep(.05)
        session.context_lock.release()
        await asyncio.wait_for(asyncio.gather(frame, receipt), 5)
        images = [e for e in wire.sent if e.get("type") == "conversation.item.create"
                  and any(part.get("type") == "input_image" for part in e.get("item", {}).get("content", []))]
        await session.close()
        assert len(images) == int(status == "completed"), (status, len(images))
    asyncio.run(exercise())


def test_the_beyond_window_fact_is_recorded_once_and_told_once_on_the_wire(host_world):
    """E1: two marks. The crossing goes into the room once per serving conversation, at once and whatever is owed (a
    record cancelled midway is recorded again); its silent wire delivery happens once, only while nothing is owed an
    answer: a requested call, an owed answer, or an offer waiting for quiet (EDGEREV E1 Opus F2) holds it back."""
    host = host_world.host
    fact = "A synthetic beyond-window fact."

    async def exercise():
        call = _call(host)
        host.beyond_window_fact = lambda: fact
        entered, release = asyncio.Event(), asyncio.Event()
        record = host.record_fact

        async def held(text):
            entered.set()
            await release.wait()
            await record(text)
        host.record_fact = held
        recording = asyncio.create_task(call.record_beyond())
        await entered.wait()
        recording.cancel()
        await asyncio.gather(recording, return_exceptions=True)
        assert call.recorded_beyond[0] != call.conversation, "a cancelled record is recorded again"
        host.record_fact = record
        before = len(host.messages)
        call.issued["requested-call"] = (call.conversation, 0)
        for _ in range(3):
            await call.record_beyond()
        assert sum(fact in str(row.get("content")) for row in host.messages[before:]) == 1, "recorded at once, once"
        for owed in ("issued", "pending_offers", None):
            call.issued.clear()
            offer = {"role": "user", "content": "an offer waiting for quiet"}
            call.pending_offers[:] = [offer] if owed == "pending_offers" else []
            if owed == "issued":
                call.issued["requested-call"] = (call.conversation, 0)
            call.tell_beyond_window()
            told = [row for row in call.pending_context_rows if fact in str(row.get("content"))]
            assert len(told) == (0 if owed else 1) and (call.told_beyond == call.conversation) is (owed is None), owed
        call.tell_beyond_window()
        assert sum(fact in str(row.get("content")) for row in call.pending_context_rows) == 1, "told once on the wire"
    asyncio.run(exercise())


def test_a_list_its_engine_answered_instead_waits_for_no_fresh_connection(host_world):
    """#4446 beside this settlement: an engine that did not take the one recorded code answers it with detection on any
    connection, so a failed candidate neither tells the mind that list waits nor arms a renewal for it. A list recorded
    later, which the serving connection never took, still waits and is told once."""
    from skills.live_conversation.call_setup import hold_instead
    host = host_world.host
    waiting = "the recorded recognition languages"

    async def exercise():
        host.state.update(languages=("bn-BD",), recognition=("bn-BD",))  # what a fresh open records for its list
        hold_instead(host.state, ("bn-BD",), ())  # the record of the setup's recognition_held, or of the in-place answer
        await _call(host).settle_candidate("rate_limit")
        assert not host.state.get("refit_after_answer"), "nothing waits for a fresh connection"
        assert not any(waiting in str(row.get("content")) for row in host.messages)
        host.state["languages"] = ("en-US", "bn-BD")  # recorded later; the serving connection never took it
        await _call(host).settle_candidate("rate_limit")
        assert host.state.pop("refit_after_answer", None) is True, "a newer list stays armed for the next answer"
        assert sum(waiting in str(row.get("content")) for row in host.messages) == 1
    asyncio.run(exercise())
