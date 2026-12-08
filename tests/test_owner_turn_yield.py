"""A send that gave a local engine to a turn the owner awaits (``transport_custody.YieldedToOwnerTurn``): its record,
its repeat, what reads its row, and the whole path on a loopback engine; no live model."""
from __future__ import annotations

import asyncio
import contextvars
import functools
import http.server
import json
import socket
import threading
import time
from types import SimpleNamespace

import pytest

from ouroboros import llm_attempt, model_concurrency as mc, net_transport, usage_accounting as ua
from ouroboros.transport_custody import (
    YieldedToOwnerTurn, attempt_end_known, outcome_unknown_on_chain, single_physical_send)
from tests._usage_store_testing import attempt_rows_in_start_order
from tests.test_pause_model_receiver import _extract, scope as scope  # noqa: F401 - the ledger's task scope fixture


def _yields(times):
    """A sender that gives the model away ``times`` times, then answers."""
    sent = []

    def send():
        sent.append(True)
        if len(sent) <= times:
            raise YieldedToOwnerTurn("gave way", cut_error="ReadError")
        return {"answer": "ok"}

    return send, sent


def _events(root):
    path = root / "logs" / "events.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


@pytest.mark.parametrize("provider, cost, final", [("local", 0.0, True), ("openai-compatible", None, False)])
def test_a_yielded_attempt_settles_as_a_known_end_returns_its_claim_and_logs_one_row(tmp_path, scope, provider, cost,
                                                                                      final):
    """Settled with the yield's own reason, never unresolved or a provider failure: the built-in model costs nothing,
    another server's price stays unknown. Its claim comes back (a second send under a limit of one is admitted), its
    end is known (another send may follow it) and one ``llm_call_yielded`` row says what happened."""
    send, _sent = _yields(1)
    request = ua.AttemptRequest(model="m", provider=provider, reservation_usd=.2)
    with ua.usage_scope(scope), ua.physical_attempt_limit(1):
        with pytest.raises(YieldedToOwnerTurn) as raised:
            ua.execute_physical_attempt(request, send, extractor=_extract)
        assert ua.execute_physical_attempt(request, send, extractor=_extract) == {"answer": "ok"}
    capture = raised.value.physical_attempt_capture
    assert capture.state == "settled" and attempt_end_known(capture, raised.value)
    assert outcome_unknown_on_chain(raised.value) is False
    yielded, answered = attempt_rows_in_start_order(tmp_path)
    assert (yielded["state"], yielded["settle_reason"], yielded["cost_usd"], bool(yielded["cost_final"])) == (
        "settled", "yielded_to_owner_turn", cost, final)
    assert "physical_failure" not in yielded and answered["state"] == "settled"
    [row] = [event for event in _events(tmp_path) if event["type"] == "llm_call_yielded"]
    assert (row["physical_attempt_id"], row["provider"], row["reason"], row["cut_error"], row["task_id"]) == (
        yielded["attempt_id"], provider, "yielded_to_owner_turn", "ReadError", "root")


@pytest.mark.parametrize("asynchronous", [False, True])
def test_the_same_prepared_request_goes_again_after_each_yield_but_never_under_one_strict_send(tmp_path, monkeypatch,
                                                                                                scope, asynchronous):
    """Ten turns of the owner in a row over one background call: it goes again after each, a new attempt each time,
    with no retry, backoff, cooldown or fallback to spend, and its answer arrives. Under one strict send it is never
    repeated."""
    executor = functools.partial(ua.execute_physical_attempt_async if asynchronous else ua.execute_physical_attempt,
                                 extractor=_extract)
    monkeypatch.setattr(llm_attempt, "execute_physical_attempt_async" if asynchronous else "execute_physical_attempt",
                        executor)
    request = ua.AttemptRequest(model="m", provider="local", reservation_usd=.2)

    def run(send):
        if asynchronous:
            async def sender():
                return send()

            return asyncio.run(llm_attempt._execute_candidate_async(request, sender, None))
        return llm_attempt._execute_candidate(request, send, None)

    send, sent = _yields(10)
    with ua.usage_scope(scope):
        assert run(send) == {"answer": "ok"}
    rows = attempt_rows_in_start_order(tmp_path)
    assert len(sent) == len(rows) == 11 and len({row["attempt_id"] for row in rows}) == 11
    assert [row["settle_reason"] for row in rows[:10]] == ["yielded_to_owner_turn"] * 10
    assert rows[10]["state"] == "settled" and rows[10].get("settle_reason") != "yielded_to_owner_turn"
    send, sent = _yields(1)
    with ua.usage_scope(scope), single_physical_send(lambda reservation: None):
        with pytest.raises(YieldedToOwnerTurn):
            run(send)
    assert len(sent) == 1


def test_route_counts_leave_a_yielded_attempt_out(tmp_path, monkeypatch, scope):
    """``route_inspection``: a send cut for the owner's turn and sent again is neither an accepted, a failed nor an
    unresolved call of its route; its answered repeat is the call."""
    from ouroboros.route_inspection import _empirical_route_stats

    monkeypatch.setattr(llm_attempt, "execute_physical_attempt",
                        functools.partial(ua.execute_physical_attempt, extractor=_extract))
    send, _sent = _yields(2)
    with ua.usage_scope(scope):
        llm_attempt._execute_candidate(ua.AttemptRequest(model="m", provider="local", reservation_usd=.2), send, None)
    seen = _empirical_route_stats(tmp_path, provider="local", model_candidates=("m",), period="24h")
    assert (seen["calls"], seen["accepted_calls"], seen["failed_calls"], seen["unresolved_calls"]) == (1, 1, 0, 0)


def test_a_yielded_send_gives_back_the_refusal_notices_it_carried(tmp_path):
    """``llm_observability.SendRefusals``: a send that carried the notice of an earlier refused send and was cut for the
    owner's turn returns it, as a send proven unsent does, so the repeat carries it; any other end keeps it consumed."""
    from ouroboros.context_view_facts import REFUSED_SENDS_KEY
    from ouroboros.llm_observability import SendRefusals

    usage = {}
    refusals = SendRefusals(None, tmp_path, None, {"round_id": "r1"}, usage)
    refusals._delivered.update(cut=[{"physical_attempt_id": "earlier"}], answered=[{"physical_attempt_id": "other"}])
    refusals.attempt_ended(SimpleNamespace(attempt_id="cut", state="settled", physical_context=None),
                           YieldedToOwnerTurn("gave way"))
    refusals.attempt_ended(SimpleNamespace(attempt_id="answered", state="settled", physical_context=None), None)
    assert usage[REFUSED_SENDS_KEY] == [{"physical_attempt_id": "earlier"}]


def _engine():
    """A loopback OpenAI-compatible engine: the first request asking to hold computes until its client leaves (and
    records how long that took); every other request answers at once."""
    held, holding = [], threading.Event()

    class Engine(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("content-length") or 0)).decode()
            if "hold" in body and not holding.is_set():
                holding.set()
                started, left = time.monotonic(), None
                self.connection.settimeout(0.02)
                while left is None and time.monotonic() - started < 20:
                    try:
                        if self.connection.recv(1, socket.MSG_PEEK) == b"":
                            left = time.monotonic() - started
                    except socket.timeout:
                        continue
                    except OSError:
                        left = time.monotonic() - started
                held.append(left)
                return
            reply = json.dumps({"id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": "local-model",
                                "choices": [{"index": 0, "message": {"role": "assistant", "content": "answer"},
                                             "finish_reason": "stop"}],
                                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Engine)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, held, holding


@pytest.mark.parametrize("asynchronous", [False, True])
def test_on_a_loopback_engine_the_owners_call_cuts_a_background_send_that_goes_again_after_it(tmp_path, monkeypatch,
                                                                                               scope, asynchronous):
    """The whole path with no number chosen: a background call holds the built-in model's one slot and computes; a call
    of a turn the owner awaits arrives, the background send's connection is shut (``local_http_client``), the engine
    sees its client leave, the owner's call is answered, and the background call goes again behind it and is
    answered too. Its first attempt is settled as a yield at no cost and logged once."""
    import openai

    server, held, holding = _engine()
    awaited = contextvars.ContextVar("owner_awaits", default=False)  # the owner's turn binding travels as a context
    monkeypatch.setattr(mc, "_owner_awaits", lambda: awaited.get())
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "")
    route = {"provider": "local", "usage_model": "local-model",
             "base_url": f"http://127.0.0.1:{server.server_address[1]}/v1"}
    outcome = {}

    def call(name, text):
        awaited.set(name == "owner")
        request = ua.AttemptRequest(model="local-model", provider="local", reservation_usd=0)
        create = dict(model="local-model", messages=[{"role": "user", "content": text}], max_tokens=5)
        try:
            with ua.usage_scope(scope):
                if asynchronous:
                    async def run():
                        async with openai.AsyncOpenAI(base_url=route["base_url"], api_key="local", max_retries=0,
                                                      http_client=net_transport.local_http_client(True)) as client:
                            async def send():
                                return await client.chat.completions.create(**create)

                            return await llm_attempt._execute_candidate_async(
                                request, mc.limit_physical_send(route, send), None)

                    reply = asyncio.run(run())
                else:
                    with openai.OpenAI(base_url=route["base_url"], api_key="local", max_retries=0,
                                       http_client=net_transport.local_http_client()) as client:
                        reply = llm_attempt._execute_candidate(
                            request, mc.limit_physical_send(route, lambda: client.chat.completions.create(**create)),
                            None)
            outcome[name] = reply.choices[0].message.content
        except BaseException as error:  # pragma: no cover - reported to the test
            outcome[name] = error

    try:
        background = threading.Thread(target=call, args=("background", "hold this long read"), name="background")
        background.start()
        assert holding.wait(30)
        owner = threading.Thread(target=call, args=("owner", "How many days are in a week?"), name="owner")
        owner.start()
        owner.join(30)
        background.join(30)
    finally:
        server.shutdown()
    assert outcome == {"owner": "answer", "background": "answer"}
    assert held and held[0] is not None and held[0] < 10  # the engine saw its client leave
    rows = attempt_rows_in_start_order(tmp_path)
    assert len(rows) == 3 and (rows[0]["settle_reason"], rows[0]["cost_usd"], bool(rows[0]["cost_final"])) == (
        "yielded_to_owner_turn", 0.0, True)
    assert all(row["state"] == "settled" for row in rows)
    assert [event["physical_attempt_id"] for event in _events(tmp_path) if event["type"] == "llm_call_yielded"] == [
        rows[0]["attempt_id"]]
