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
