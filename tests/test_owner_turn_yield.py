"""A send that gave a local engine to a turn the owner awaits (``transport_custody.YieldedToOwnerTurn``): its record,
its repeat, what reads its row, and the whole path on a loopback engine; no live model."""
from __future__ import annotations

import asyncio
import contextvars
import functools
import http.server
import json
import os
import socket
import threading
import time
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import llm_attempt, model_concurrency as mc, model_wait, net_transport, usage_accounting as ua
from ouroboros.transport_custody import (
    YieldedToOwnerTurn, attempt_end_known, outcome_unknown_on_chain, single_physical_send)
from tests._ollama import TARGET, OllamaHTTP, chat, completed
from tests._ollama import install_http as install_http  # noqa: F401 - fixture
from tests._usage_store_testing import attempt_rows_in_start_order
from tests._live_world import host_world as host_world  # noqa: F401 - a real call host over its own installation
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


@pytest.mark.parametrize("asynchronous", [False, True])
def test_a_yield_whose_settlement_was_not_recorded_is_not_sent_again(tmp_path, monkeypatch, scope, asynchronous):
    """Review r6 (Astra): the same request goes again only once its yielded attempt is recorded settled. When that
    ledger write fails, the attempt stays dispatched, the yield goes on as an unsettled outcome (the existing
    unknown-outcome path), and nothing is sent a second time over an attempt left open."""
    name = "execute_physical_attempt_async" if asynchronous else "execute_physical_attempt"
    monkeypatch.setattr(llm_attempt, name, functools.partial(getattr(ua, name), extractor=_extract))
    transition = ua._transition

    def failing(reservation, state, **fields):
        if state == "settled" and fields.get("settle_reason") == YieldedToOwnerTurn.code:
            raise OSError("the ledger write of this settlement failed")
        return transition(reservation, state, **fields)

    monkeypatch.setattr(ua, "_transition", failing)
    send, sent = _yields(1)
    request = ua.AttemptRequest(model="m", provider="local", reservation_usd=.2)

    async def sender():
        return send()

    with ua.usage_scope(scope), pytest.raises(YieldedToOwnerTurn) as raised:
        if asynchronous:
            asyncio.run(llm_attempt._execute_candidate_async(request, sender, None))
        else:
            llm_attempt._execute_candidate(request, send, None)
    assert len(sent) == 1 and [row["state"] for row in attempt_rows_in_start_order(tmp_path)] == ["dispatched"]
    assert outcome_unknown_on_chain(raised.value) is True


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


def _until_gone(connection):
    """Compute for a request until its client leaves: the seconds that took (None after 20 s)."""
    started, left = time.monotonic(), None
    connection.settimeout(0.02)
    while left is None and time.monotonic() - started < 20:
        try:
            if connection.recv(1, socket.MSG_PEEK) == b"":
                left = time.monotonic() - started
        except socket.timeout:
            continue
        except OSError:
            left = time.monotonic() - started
    return left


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
                held.append(_until_gone(self.connection))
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


def test_a_call_of_the_owners_goes_first_on_the_built_in_model_too(host_world, monkeypatch):
    """A call is a turn the owner awaits (``model_wait.owner_awaits_current_call``: Main, a project room, a call). In
    through its door: the call-open handler (``gateway/call_ws.py``) writes the opening message, the supervisor routes
    it (``server._process_bridge_updates``) and admits it on the call's own thread (``inline_call``), the real task
    entry (``OuroborosAgent.handle_task``) runs the call (``LiveConversationTurn.run``) with a test voice session, and
    its ordinary tool batch (``host.tool_batch``) runs a tool that asks the built-in model through the public
    ``LLMClient.chat(use_local=True)``. With no number chosen, a background call holding the engine is cut soon after the
    call's ticket appears in the engine's queue, the call's request is answered and recorded under the call's own task,
    and the background call goes again after it and is answered too (Astra's door probe, hf-fu1b).
    The realtime voice session itself never meets this queue (``realtime_turn``: ``use_local=False``)."""
    import copy
    import queue as call_bus

    from starlette.applications import Starlette
    from starlette.testclient import TestClient

    import server
    from ouroboros import call_protocol as cp, model_wait, subagent_runtime
    from ouroboros.call_peers import close_hub, get_hub
    from ouroboros.contracts.live_conversation import LiveOptions
    from ouroboros.gateway.call_ws import call_routes
    from ouroboros.llm import LLMClient
    from ouroboros.settings_integrity import task_settings_snapshot
    from ouroboros.task_carrier import EXECUTOR_INLINE_CALL, carrier_executor
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.tool_context import ToolContext
    from supervisor import message_bus, queue, state, worker_chat_lane, workers
    from tests._agent_entry_helpers import task_entry_agent
    from tests.conversation_carrier_support import isolate_lane_pool, join_host_lane_carriers
    from tests.test_live_tool_continuity import invocation

    world, seen, errors, done = host_world, {}, {}, threading.Event()
    root = world.env.drive_root
    engine, held, holding = _engine()
    monkeypatch.setenv("LOCAL_MODEL_PORT", str(engine.server_address[1]))  # the built-in model is the loopback engine
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "")  # no number chosen: the built-in model, one at a time
    monkeypatch.setenv("TOTAL_BUDGET", "1000")
    monkeypatch.setattr("ouroboros.agent_startup_checks.check_stray_server_processes",
                        lambda _env: ({"status": "ok"}, 0))  # no process census of this machine
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *_a, **_k: (True, ""))  # no light-model check
    monkeypatch.setattr("ouroboros.live_usage.get_catalog_quote", lambda *_a, **_k: None)  # no live price
    isolate_lane_pool(monkeypatch, root, event_q=call_bus.Queue())
    monkeypatch.setattr(queue, "INITIALIZED", True)  # this process owns the supervisor queue, as the server does
    monkeypatch.setattr(queue, "OWNER_PID", os.getpid())
    monkeypatch.setattr(workers, "REPO_DIR", world.env.repo_dir)
    monkeypatch.setattr(workers, "repo_writer_admission_closed", lambda: "")
    monkeypatch.setattr(workers, "send_with_budget", lambda *_a, **_k: True)
    monkeypatch.setattr(subagent_runtime, "apply_task_start_settings_or_disclose",
                        lambda *_a, **_k: task_settings_snapshot({}, os.environ))
    monkeypatch.setattr(state, "load_state", lambda **_k: {})  # the direct turn's prestart money gate: money left
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 1000.0)

    def ask(text):  # the public call to the built-in model
        return LLMClient().chat(messages=[{"role": "user", "content": text}], model="local-model", use_local=True,
                                max_tokens=32, timeout=24)[0]["content"]

    def tool(_ctx, **_kwargs):  # an ordinary tool of the call that asks the built-in model
        seen["tool_awaited"] = model_wait.owner_awaits_current_call()
        return ask("How many days are in a week?")

    async def feature(host):  # the call's feature, its voice session the test's: one ordinary tool batch
        seen["host_awaited"] = model_wait.owner_awaits_current_call()

        async def consume(session):
            seen["voice_open"] = session.opened
            await host.tool_batch([invocation("call-tool", "get_task_result", task_id="probe")])
            seen["tool_answer"] = next(row["content"] for row in host.messages
                                       if row.get("tool_call_id") == "call-tool")

        await host.session(consume, LiveOptions())

    monkeypatch.setitem(world.feature, "handler", feature)

    def body(task):  # the call's run, as the agent's task body starts it
        try:
            seen.update(task=task, usage_category=ua.current_usage_scope().category)
            ctx = ToolContext(repo_dir=world.env.repo_dir, drive_root=root, branch_dev="fixture", task_id=task["id"],
                              current_chat_id=1, is_direct_chat=task["_is_direct_chat"],
                              task_metadata=task["metadata"], task_contract={})
            ctx.context_fit_plan, ctx.emit_progress_fn = world.ctx.context_fit_plan, lambda *_a, **_k: None
            ctx.model_wait_context = model_wait.current_model_wait()
            ctx.model_wait_context.tool_context = ctx
            tools = world.host.tools.copy_for(ctx)
            tools.override_handler("get_task_result", tool)
            agent._realtime_turn.run(ctx, copy.deepcopy(world.host.messages), tools, task=task, initial_effort="high")
            return []
        except BaseException as error:  # pragma: no cover - reported to the test
            errors["call"] = repr(error)
            raise
        finally:
            done.set()

    agent = task_entry_agent(root, body)
    monkeypatch.setattr(workers, "_get_chat_agent", lambda: agent)

    def background():  # a background call: no turn of the owner's is bound on its thread
        try:
            with ua.usage_scope(ua.UsageScope(drive_root=root, task_id="background", root_task_id="background")):
                seen["background_awaited"] = model_wait.owner_awaits_current_call()
                seen["background_answer"] = ask("hold this long read")
        except BaseException as error:  # pragma: no cover - reported to the test
            errors["background"] = repr(error)

    step, ticket = mc._Waiter.step, []

    def stepped(waiter):  # the moment the call's ticket appears in the engine's queue, behind the background holder
        taken = step(waiter)
        if waiter.awaited and waiter.queued and not ticket:
            ticket.append(time.monotonic())
        return taken

    monkeypatch.setattr(mc._Waiter, "step", stepped)
    write_task_result(root, "background", "running", root_task_id="background")
    holder = threading.Thread(target=background, name="background")
    holder.start()
    supervisor = SimpleNamespace(DRIVE_ROOT=root, PENDING=workers.PENDING, RUNNING=workers.RUNNING,
                                 load_state=lambda: {"owner_id": 1, "owner_chat_id": 1},
                                 update_state=lambda mutate: mutate({"owner_id": 1, "owner_chat_id": 1}),
                                 handle_chat_direct=worker_chat_lane.handle_chat_direct)
    call_id = ""
    try:
        assert holding.wait(25), errors
        hold_began = time.monotonic()  # the engine computes for the background request from here (``_until_gone``)
        with TestClient(Starlette(routes=call_routes())) as web:
            opened = web.post("/api/call/open", json={"chat_id": 1, "client_message_id": "start",
                                                       "feature": "fixture:call"})
            assert opened.status_code == 200, opened.text
            call_id = opened.json()["call_id"]
            get_hub(call_id).join(cp.PeerInfo("owner", cp.PEER_OWNER, True, True), 24000)
            server._process_bridge_updates(message_bus.get_bridge(), 0, supervisor, timeout=0)  # the opening, routed
        assert done.wait(35), (errors, seen)
    finally:
        holder.join(28)
        if call_id:
            close_hub(call_id, "fixture_done")
        join_host_lane_carriers()
        engine.shutdown()
        engine.server_close()
    assert (seen.get("host_awaited"), seen.get("tool_awaited"), seen.get("background_awaited")) == (
        True, True, False), (seen, errors)  # ranked by the call's own binding
    task = seen["task"]
    assert not errors and carrier_executor(task) == EXECUTOR_INLINE_CALL and task["metadata"]["work_kind"] == "owner"
    assert task["origin_message_ref"].get("row_sha256") and seen["usage_category"] == "task"  # the door's own message
    assert seen["voice_open"] and seen["tool_answer"] == seen["background_answer"] == "answer"
    assert held and held[0] is not None and ticket  # the engine saw the background client leave: its send was cut
    assert hold_began + held[0] - ticket[0] < 10, (held, ticket, hold_began)  # within 10 s of the call's ticket
    rows = attempt_rows_in_start_order(root)
    assert [(row["task_id"], row["state"], row.get("settle_reason")) for row in rows] == [
        ("background", "settled", "yielded_to_owner_turn"), (task["id"], "settled", None),
        ("background", "settled", None)], rows  # the call's own request, answered between the background's two


@pytest.mark.parametrize(("ended", "asynchronous"), [
    ("", False), ("", True), ("repeat in line", False), ("repeat in line", True), ("first send in line", False),
    ("sending", False), ("sending, reply lost", False)])
def test_a_built_in_send_that_gave_way_is_not_sent_again_once_its_async_caller_left(tmp_path, monkeypatch, scope,
                                                                                    ended, asynchronous):
    """Through the public call of the built-in model: a background call's first send is cut by its real ``SendCut`` for
    a call the owner awaits (its socket shut, the attempt settled as a yield) and its repeat waits in line behind that
    call. Stopped there, or while its first send waits there, it sends nothing more: once the owner's call lets go there
    is no further POST, its row is released, never settled or left unresolved, its claim comes back and no ticket stays.
    So it is for ``chat_async`` (its sync send in a worker thread) whose caller is cancelled. Not stopped, the repeat
    goes and is answered; Stop does not cut a send that began, and if its reply is lost then, the attempt stays
    unresolved with its claim spent: the send may have reached the engine."""
    from ouroboros import local_model
    from ouroboros.llm import LLMClient
    from ouroboros.transport_custody import _capture_on_chain
    from tests._ollama import MESSAGES, _chat_completion

    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "")  # the built-in model: one request at a time
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("LOCAL_MODEL_PORT", "31337")
    monkeypatch.setattr(local_model, "get_manager", lambda **_: SimpleNamespace(
        serving_context_evidence=lambda **_: {}, measure_prepared_input=lambda *a, **k: None, serving_artifact=dict))
    monkeypatch.setattr(local_model, "local_dispatch_port", lambda: 31337)
    client, posts, stop = LLMClient(api_key="test-only"), [], []
    first_started, worker_ended, chat_local = threading.Event(), threading.Event(), client._chat_local

    def worker(*args, **kwargs):  # the worker thread's whole call
        try:
            return chat_local(*args, **kwargs)
        finally:
            worker_ended.set()

    def wire(_transport, request):
        posts.append(request.url.path)
        if len(posts) > 1:
            stop.extend([True] if ended.startswith("sending") else [])
            if ended == "sending, reply lost":
                raise httpx.ReadError("the reply was lost", request=request)
            return _chat_completion("served after the owner")
        host, peer = socket.socketpair()  # the first send computes until its own connection is shut
        try:
            net_transport._SEND_CUT.get().record(host)
            first_started.set()
            peer.settimeout(20)
            assert peer.recv(1) == b"", "the owner's call did not shut the background send"
        finally:
            host.close()
            peer.close()
        raise httpx.ReadError("the engine saw its client leave", request=request)

    monkeypatch.setattr(client, "_chat_local", worker)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", wire)
    route = mc.built_in_route(31337)

    async def until(predicate):
        for _ in range(2000):
            if predicate():
                return
            await asyncio.sleep(0.01)
        raise AssertionError("timed out")

    in_line = ended.endswith("in line")

    async def run():
        with mc.owner_action_calls():
            owner = mc._Waiter("local-model", True, None, route, None, None)
        if ended == "first send in line":
            assert owner.step()  # the owner's call holds the model before the background one's first send
        call = dict(max_tokens=32, reasoning_effort="high", use_local=True, no_proxy=True)
        work = asyncio.create_task(client.chat_async(MESSAGES, "local-model", **call) if asynchronous
                                   else asyncio.to_thread(client.chat, MESSAGES, "local-model", **call))
        try:
            if ended != "first send in line":
                await until(lambda: first_started.is_set() or work.done())
                assert not owner.step()  # the owner's call waits behind the background one, which is cut
                await until(owner.step)
            await until(lambda: any(owner.directory.glob("*.ticket")))  # the send waits in line behind it
            if in_line:
                work.cancel() if asynchronous else stop.append(True)
                with pytest.raises(asyncio.CancelledError if asynchronous else model_wait.ModelWaitInterrupted):
                    await work
        finally:
            owner.close()
        if ended == "sending, reply lost":
            with pytest.raises(Exception) as lost:
                await work
            assert _capture_on_chain(lost.value).state == "unresolved"
        reply = await work if ended in ("", "sending") else None
        await until(worker_ended.is_set)
        assert [path.name for path in owner.directory.iterdir() if path.suffix in (".ticket", ".slot", ".held")] == []
        return reply

    with ua.usage_scope(scope), ua.physical_attempt_limit(1), model_wait.task_model_wait_scope(
            task={"id": "root", "_attempt": 1}, drive_root=tmp_path, event_queue=None, worker_slot_held=False,
            owner_control=lambda: "cancelled" if stop else None):
        reply = asyncio.run(run())
        assert ua._PHYSICAL_LIMIT.get().used == (0 if in_line else 1)
    rows = attempt_rows_in_start_order(tmp_path)
    if in_line:  # it ended in line, nothing sent
        earlier = 1 if ended == "repeat in line" else 0
        assert posts == ["/v1/chat/completions"] * earlier, "the worker sent again after its caller left"
        assert [(row["state"], row["reason"]) for row in rows[earlier:]] == [("released", "before_dispatch_failed:" + (
            "ModelSlotCancelled" if asynchronous else "_PhysicalSendNotStarted"))]
        if not earlier:
            return
    assert (rows[0]["state"], rows[0]["settle_reason"]) == ("settled", "yielded_to_owner_turn")
    [cut] = [event for event in _events(tmp_path) if event["type"] == "llm_call_yielded"]
    assert cut["physical_attempt_id"] == rows[0]["attempt_id"]  # #5181 item 5: the cut send's own time, as its row's
    assert cut["duration_ms"] >= 0 and rows[0]["duration_ms"] == cut["duration_ms"]
    if not in_line:
        lost = ended == "sending, reply lost"
        assert posts == ["/v1/chat/completions"] * 2 and (lost or reply[0]["content"] == "served after the owner")
        assert [row["state"] for row in rows] == ["settled", "unresolved" if lost else "settled"]


@pytest.mark.parametrize("where", ["in line", "first send in line", "sending"])
def test_an_async_repeat_cancelled_in_line_ends_unsent_and_gives_its_claim_back(monkeypatch, scope, where):
    """#5181 item 3 (review r6b, Astra): an async background request gave the built-in model to a call the owner awaits
    and its repeat waits in line behind that call, the repeat's attempt already dispatched. A cancellation there, before
    its send begins, ends that attempt as not sent (``_usage_wait.PresendReadCancelled``): released, its claim given
    back, no ticket left, and the caller sees a cancellation; so does a first send cancelled while it waits in line
    behind the owner's call. Cancelled once its send began, the attempt keeps the record it had (unresolved: the send
    may have reached the engine)."""
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "")  # the built-in model: one request at a time
    route = mc.built_in_route(30303)
    request = ua.AttemptRequest(model="local-model", provider="local", reservation_usd=0)

    async def until(predicate):
        for _ in range(2000):
            if predicate():
                return
            await asyncio.sleep(0.01)
        raise AssertionError("timed out")

    async def run():
        first, yielded, second, calls = asyncio.Event(), asyncio.Event(), asyncio.Event(), []

        async def send():
            calls.append(len(calls) + 1)
            if len(calls) == 1:  # the background send computes until a call the owner awaits arrives
                first.set()
                await yielded.wait()
                raise YieldedToOwnerTurn("gave way", cut_error="ReadError")
            second.set()
            await asyncio.Event().wait()  # the repeat's send, never answered

        with ua.usage_scope(scope), ua.physical_attempt_limit(1):
            with mc.owner_action_calls():
                owner = mc._Waiter("local-model", True, None, route, None, None)
            if where == "first send in line":
                assert owner.step()  # the owner's call holds the model before the background request's first send
            work = asyncio.create_task(
                llm_attempt._execute_candidate_async(request, mc.limit_physical_send(route, send), None))
            try:
                if where != "first send in line":
                    await until(first.is_set)
                    assert not owner.step()  # the owner's call waits behind the background send, which gives way
                    yielded.set()
                    await until(owner.step)
                if where == "sending":
                    owner.close()
                    await until(second.is_set)  # the repeat's send began
                else:
                    await until(lambda: any(owner.directory.glob("*.ticket")))  # the send waits behind the call
                work.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await work
            finally:
                owner.close()
            live = [path.suffix for path in owner.directory.iterdir() if path.suffix in (".ticket", ".slot", ".held")]
            return calls, work.cancelled(), ua._PHYSICAL_LIMIT.get().used, live

    calls, cancelled, used, live = asyncio.run(run())
    *earlier, last = attempt_rows_in_start_order(scope.drive_root)  # the cancelled attempt is the last
    assert [(row["state"], row["settle_reason"]) for row in earlier] == (
        [] if where == "first send in line" else [("settled", "yielded_to_owner_turn")])
    assert cancelled and not live
    if where == "sending":
        assert calls == [1, 2] and (last["state"], used) == ("unresolved", 1)
    else:
        assert calls == ([] if where == "first send in line" else [1]), "the request was sent after its caller left"
        assert (last["state"], last.get("reason"), used) == (
            "released", "before_dispatch_failed:PresendReadCancelled", 0)



class _LocalOllama(OllamaHTTP):
    """``tests._ollama.OllamaHTTP`` whose model is a file of its own (``model_info`` names its ``architecture``: a
    local engine) in the manifest ``manifest`` names (``""``: none named), not loaded until a chat loads it."""

    def __init__(self, window=80_000):
        super().__init__(window=window, loaded=False)
        self.manifest, self.architecture = "sha256:local", "qwen35"
        self.loaded_digest = "sha256:test-model"

    def __call__(self, request):
        if request.url.path == "/api/show":
            return httpx.Response(200, json={
                "model_info": {"general.architecture": self.architecture,
                               f"{self.architecture}.context_length": 131072},
                "capabilities": ["completion"], "manifests": [{"digest": self.manifest, "selected": True}]})
        response = super().__call__(request)
        if self.loaded and request.url.path == "/api/ps" and self.loaded_digest != "sha256:test-model":
            body = response.json()
            body["models"][0]["digest"] = self.loaded_digest
            return httpx.Response(200, json=body)
        return response


@pytest.mark.parametrize("change", ["replaced", "replaced-without-window", "unloaded", "unloaded-replaced-tag"])
def test_ollama_auto_sizing_does_not_reuse_a_replaced_loaded_digest(install_http, monkeypatch, change):
    from ouroboros import capability_evidence as ce, config
    from ouroboros.density_identity import target_scope
    from ouroboros.llm_routing import resolve_target
    from ouroboros.reviewer_window import resolve_reviewer_window
    from ouroboros.server_window import ollama_window_request, read_ollama_window

    server, paths, unavailable = _LocalOllama(), [], False

    def handle(request):
        paths.append(request.url.path)
        if unavailable and request.url.path == "/api/ps":
            return httpx.Response(503, json={"error": "no statement"})
        return server(request)

    install_http(handle)
    server.loaded = True
    if change == "unloaded":
        server.manifest = ""  # the first fit's only tokenization witness is the loaded digest
    root = ce.canonical_evidence_root()
    monkeypatch.setattr(config, "DATA_DIR", root)
    monkeypatch.setattr(config, "runtime_settings", lambda: {
        "OPENAI_COMPATIBLE_BASE_URL": TARGET["base_url"], "OPENAI_COMPATIBLE_API_KEY": "test-only"})
    model = TARGET["requested_model"]

    def sizing(fetch=True):
        return resolve_reviewer_window(model, use_local=False, allow_fetch=fetch)

    first = sizing()
    assert first.window_tokens == server.window and first.density_scope.startswith("tokenizer-v1:ollama:")
    ce.record_token_density(root, model, tokenizer=first.density_scope, prompt_chars=80_000, prompt_tokens=20_000)
    assert ce.resolve_review_token_density(root, model, tokenizer=first.density_scope)[1] == "measured"
    unavailable = True
    assert sizing().density_scope == first.density_scope  # a failed read alone does not withdraw the selection
    unavailable = False
    if change.startswith("replaced"):
        server.loaded_digest = "sha256:another-runner"
        if change == "replaced-without-window":
            server.window = None  # matched runner and a new digest, but no numeric publication
    else:
        server.loaded = False
        server.manifest = "sha256:repulled"
    after = sizing()
    assert after.window_tokens == (first.window_tokens if server.loaded else 0)
    assert after.density_scope == ""
    assert ce.resolve_review_token_density(root, model, tokenizer=after.density_scope)[1] == "cold_conservative"
    count = len(paths)
    cached = sizing(fetch=False)
    assert (cached.window_tokens, cached.density_scope) == (after.window_tokens, "")
    assert len(paths) == count
    unavailable = True
    assert sizing().density_scope == ""
    assert not server.posts and paths.count("/api/show") == 1
    if change != "unloaded-replaced-tag":
        return

    # A positive size from another runner cannot by itself restore the old manifest.
    unavailable = False
    server.loaded, server.loaded_digest = True, "sha256:another-runner"
    reloaded = sizing()
    assert (reloaded.window_tokens, reloaded.density_scope) == (server.window, "")
    count = len(paths)
    cached = sizing(fetch=False)
    assert (cached.window_tokens, cached.density_scope) == (server.window, "")
    assert len(paths) == count and paths.count("/api/show") == 1 and not server.posts

    # An explicit fit already reads /show and can use its new selection even while unloaded.
    server.loaded = False
    target = resolve_target(model, config.runtime_settings())
    native = ollama_window_request(target["provider"], model, target["base_url"], api_key="test-only",
                                    headers=None, target=target)
    assert read_ollama_window(native[0], 64_000) == 64_000
    assert target["ollama_record"]["selected"] == server.manifest and paths.count("/api/show") == 2
    selected = target_scope(target)
    assert selected not in ("", first.density_scope) and not server.posts
    count = len(paths)
    assert sizing(fetch=False).density_scope == selected and len(paths) == count


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("closing", ["unloaded", "different-digest", "digest-without-window", "unknown", "unavailable"])
def test_ollama_closing_ps_can_withdraw_density_independently_of_window(install_http, monkeypatch, scope,
                                                                      asynchronous, closing):
    from ouroboros import capability_evidence as ce, config
    from ouroboros.llm_ollama import is_ollama
    from ouroboros.llm_routing import resolve_target
    from ouroboros.reviewer_window import resolve_reviewer_window

    server, paths = _LocalOllama(), []
    server.loaded = True
    root = ce.canonical_evidence_root()
    settings = {"OPENAI_COMPATIBLE_BASE_URL": TARGET["base_url"], "OPENAI_COMPATIBLE_API_KEY": "test-only"}
    monkeypatch.setattr(config, "DATA_DIR", root)
    monkeypatch.setattr(config, "runtime_settings", lambda: settings)
    model = TARGET["requested_model"]

    def handle(request):
        paths.append(request.url.path)
        if request.url.path != "/api/ps" or not server.posts:
            return server(request)
        if closing == "unavailable":
            return httpx.Response(503, json={"error": "no statement"})
        runner = {"name": server.posts[0]["model"]}
        if closing in {"different-digest", "digest-without-window"}:
            runner["digest"] = "sha256:another-runner"
        if closing == "different-digest":
            runner["context_length"] = server.window  # same load window, another tokenizer witness
        return httpx.Response(200, json={"models": [] if closing == "unloaded" else [runner]})

    install_http(handle)
    first = resolve_reviewer_window(model, use_local=False)
    assert first.window_tokens == server.window and first.density_scope.startswith("tokenizer-v1:ollama:")
    ce.record_token_density(root, model, tokenizer=first.density_scope, prompt_chars=80_000, prompt_tokens=20_000)
    assert ce.resolve_review_token_density(root, model, tokenizer=first.density_scope)[1] == "measured"

    target = resolve_target(model, settings)
    assert is_ollama(target, before_send=True)  # use the same previously observed tag
    with ua.usage_scope(scope):
        message, usage = chat(asynchronous=asynchronous, target=target, window=0)
    assert message["content"] == "391" and usage["prompt_tokens"] == 25
    assert paths[-2:] == ["/api/chat", "/api/ps"] and len(server.posts) == 1 and paths.count("/api/show") == 1
    count = len(paths)
    cached = resolve_reviewer_window(model, use_local=False, allow_fetch=False)
    assert len(paths) == count
    assert cached.window_tokens == (0 if closing == "unloaded" else first.window_tokens)
    retained = closing in {"unknown", "unavailable"}
    assert cached.density_scope == (first.density_scope if retained else "")
    assert ce.resolve_review_token_density(root, model, tokenizer=cached.density_scope)[1] == (
        "measured" if retained else "cold_conservative")


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("change,store_unavailable", [
    pytest.param("same-model", False, id="same-model"),
    pytest.param("selected-manifest", False, id="selected-manifest"),
    pytest.param("show-unavailable", False, id="show-unavailable"),
    pytest.param("show-write-lost", False, id="show-write-lost"),
    pytest.param("loaded-digest", False, id="loaded-digest"),
    pytest.param("loaded-digest", True, id="loaded-digest-both-writes-fail"),
])
def test_ollama_settlement_does_not_teach_a_pre_wait_manifest(install_http, monkeypatch, scope, asynchronous, change,
                                                             store_unavailable):
    import inspect
    from ouroboros import capability_evidence as ce, llm_ollama
    from ouroboros.context_measurement import bounded_prompt_tokens_for_payload
    from ouroboros.density_identity import target_scope

    server, waiting = _LocalOllama(), []

    def handle(request):
        if waiting and change == "show-unavailable" and request.url.path == "/api/show":
            return httpx.Response(503, json={"error": "no statement"})
        return server(request)

    install_http(handle)
    server.loaded = True
    # Every branch must receive a sample eligible for density calibration.
    evaluated_tokens = 5_600
    server.reply = completed(prompt_eval_count=evaluated_tokens)
    target = dict(TARGET)
    assert llm_ollama.is_ollama(target, before_send=True)
    prepared = target_scope(target)
    assert prepared.startswith("tokenizer-v1:ollama:")

    def queued(_route, send, *, after_wait):
        def dispatch():
            waiting.append(True)
            if change in {"selected-manifest", "show-write-lost"}:
                server.manifest = "sha256:another-manifest"
            elif change == "loaded-digest":
                server.loaded_digest = "sha256:another-runner"
            after_wait()
            return send()

        async def dispatch_async():
            return await dispatch()

        return dispatch_async if inspect.iscoroutinefunction(send) else dispatch

    monkeypatch.setattr(mc, "limit_physical_send", queued)
    if change == "show-write-lost":
        store = ce._store_evidence
        monkeypatch.setattr(ce, "_store_evidence", lambda root, kind, *a, **kw: (
            False if kind == "native_protocols" else store(root, kind, *a, **kw)))
    writes = []

    def refuse(operation, *_args, **_kwargs):
        writes.append(operation)
        raise RuntimeError("fixture: usage store unavailable after reply")

    if store_unavailable:
        for operation in ("settle_attempt", "mark_unresolved"):
            monkeypatch.setattr(ua, operation, functools.partial(refuse, operation))
    options = dict(target=target, window=0, messages=[{"role": "user", "content": "ordinary question " * 1_200}],
                   tools=None, reasoning_effort="high", max_tokens=2048, tool_choice="auto")

    async def send_async():
        result = await llm_ollama.chat_ollama_async(**options)
        return result, ua.last_physical_attempt_capture()

    with ua.usage_scope(scope):
        if asynchronous:
            (message, usage), capture = asyncio.run(send_async())
        else:
            message, usage = llm_ollama.chat_ollama(**options)
            capture = ua.last_physical_attempt_capture()
    assert message["content"] == "391" and len(server.posts) == 1
    estimate = bounded_prompt_tokens_for_payload(server.posts[0], 0)
    assert ce._density_of(4 * estimate, evaluated_tokens) > 0
    assert usage["prompt_tokens"] == evaluated_tokens and "_density_route_confirmed" not in usage
    [row] = attempt_rows_in_start_order(scope.drive_root)
    assert capture.attempt_id == row["attempt_id"]
    assert capture.state == row["state"] == ("dispatched" if store_unavailable else "settled")
    assert writes == (["settle_attempt", "mark_unresolved"] if store_unavailable else [])
    if not store_unavailable:
        assert row["prompt_tokens"] == evaluated_tokens
    assert (capture.density_scope or "") == (prepared if change == "same-model" else "")
    assert (target_scope(target) != prepared) == (change in {"selected-manifest", "show-unavailable", "show-write-lost"})
    if change in {"show-unavailable", "show-write-lost"}:
        assert target["ollama_record"]["selected"] == "sha256:local"
        assert not target_scope(target)
    assert target["ollama_record"]["digest"] == server.loaded_digest
    evidence = ce._read(scope.drive_root).get("token_density", {})
    _, density_source = ce.resolve_review_token_density(
        scope.drive_root, target["requested_model"], tokenizer=prepared,
    )
    if change == "same-model":
        assert set(evidence) == {prepared}
        [witness] = evidence[prepared]["pairs"]
        assert (witness["prompt_chars"], witness["prompt_tokens"]) == (4 * estimate, evaluated_tokens)
        assert density_source == "measured"
    else:
        assert not evidence
        assert density_source == "cold_conservative"


@pytest.mark.parametrize("server", ["native Ollama", "llama.cpp", "new llama.cpp alias"])
def test_the_settings_test_of_an_own_server_is_the_owners_own_action_and_a_background_holder_gives_way(
        install_http, monkeypatch, tmp_path, server):
    """Review r6 (В1): the owner pressed Test on their own server (``llm_probe.probe_provider_readiness``: native
    Ollama, or ``_send_probe`` on a compatible server that stated itself a local engine) while a background call holds
    the engine's one slot. The Test is their own action, as the built-in model's is (``model_concurrency.
    owner_action_calls``): its slot is ranked as theirs, the background holder is cut and lets go, and the Test answers
    without waiting for it. A new alias with no saved check still recognizes the same engine and waits behind
    a non-yielding holder. No cut is armed for the Test itself."""
    from ouroboros import config, llm_attempt, llm_ollama_guard, llm_routing
    from ouroboros.llm import LLMClient
    from ouroboros.provider_models import CONNECTIONS_KEY
    from ouroboros.utils import atomic_write_json
    from tests._ollama import LlamaCppHTTP

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "")  # a local engine: one request at a time
    monkeypatch.setenv("TOTAL_BUDGET", "10")
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    atomic_write_json(tmp_path / "settings.json", {})
    monkeypatch.setattr(llm_attempt, "require_physical_dispatch_window", lambda: None)
    mc.reset_for_tests()
    ordinals, watches = [], []
    watch = mc._YieldWatch
    monkeypatch.setattr(mc, "_YieldWatch", lambda waiter, cut: watches.append(waiter.awaited) or watch(waiter, cut))
    fake = _LocalOllama() if server == "native Ollama" else LlamaCppHTTP()

    def answer(request):
        if request.method == "POST" and request.url.path in ("/api/chat", "/v1/chat/completions"):
            ordinals.extend(int(path.name.split("-")[0])
                            for path in (tmp_path / "state" / "model_concurrency").glob("*/*.slot"))
        return fake(request)

    install_http(answer)
    model = "openai-compatible::mock-model"
    settings = {"OUROBOROS_MODEL": model, "OPENAI_COMPATIBLE_BASE_URL": TARGET["base_url"],
                "OPENAI_COMPATIBLE_API_KEY": "test-only"}
    route = llm_routing.resolve_target(model, settings=settings)
    if server == "native Ollama":
        route = {**route, "ollama_record": {"protocol": "ollama", "local_model": True}}
    else:
        llm_ollama_guard.note_check(route, "llama.cpp")  # what an earlier send's own check identified there
    assert mc.stated_local_engine(route)

    test_model = model
    new_alias = server == "new llama.cpp alias"
    if new_alias:
        test_model = "openai-compatible@fresh::mock-model"
        settings[CONNECTIONS_KEY] = [{"kind": "openai-compatible", "name": "fresh", "base_url": TARGET["base_url"],
                                      "api_key": "test-only"}]
        draft = llm_routing.resolve_target(test_model, settings=settings)
        assert not mc.stated_local_engine(draft)

    class Cut:  # ``net_transport.SendCut`` as the queue sees it
        def __init__(self):
            self.done = threading.Event()

        def cut(self):
            self.done.set()

    cut, holding = Cut(), threading.Event()

    def background():  # a background generation on the server the Test reaches, its send cuttable
        with mc.model_call_slot(model, False, route=route, cut=None if new_alias else cut):
            holding.set()
            cut.done.wait(10)  # it ends once its connection is shut

    holder = threading.Thread(target=background, name="background")
    holder.start()
    try:
        assert holding.wait(30)
        result = LLMClient().probe_provider_readiness(test_model, settings=settings, timeout=1.5 if new_alias else 5.0)
        if new_alias:
            assert not result["ok"] and "The request was not sent" in result["error"], result
            assert not ordinals and not list((tmp_path / "state" / "model_concurrency").glob("*/*.ticket"))
            assert not mc.stated_local_engine(draft), "Test persisted an observation on the unused connection"
    finally:
        if new_alias:
            cut.done.set()  # release the non-yielding holder even if the test fails
        holder.join(30)
    if new_alias:
        result = LLMClient().probe_provider_readiness(test_model, settings=settings, timeout=5.0)
        assert result["ok"] and len(ordinals) == 1, result
        assert not mc.stated_local_engine(draft)
        return
    assert result["ok"] is True, result
    assert cut.done.is_set(), "the background generation did not give way to the Test"
    assert ordinals and all(ordinal < mc._BACKGROUND for ordinal in ordinals)  # the Test's slot: the owner's own
    assert watches == [False], "only the background holder's send can be cut"
    mc.reset_for_tests()


@pytest.mark.parametrize("case", ["its own load", "a load made while it waited unsent", "a load it does not fit",
                                  "another manifest", "a tag that names no manifest"])
def test_after_a_wait_a_cold_request_goes_only_under_the_load_its_own_attempt_made(install_http, monkeypatch, case):
    """``llm_ollama._native_send``, Auto, prepared cold: its first attempt loads the model and gives way; after the
    wait the same request goes under that load. Any other change still holds it, as before: a load another call made
    while its first attempt waited unsent, a load the prepared request does not fit, another manifest under the tag.
    Review r6 (Astra): "the same manifest" needs one Ollama named; a tag that names none, whose re-read now finds
    another architecture, is not the model its attempt loaded (two unnamed manifests are no identity)."""
    from ouroboros.llm_ollama_wire import OllamaRouteUnsettledError

    server = install_http(_LocalOllama(window=64 if case == "a load it does not fit" else 80_000))
    unsent = case == "a load made while it waited unsent"
    if case == "a tag that names no manifest":
        server.manifest = ""

    def reply(_body):
        if len(server.posts) == 1 and not unsent:
            raise YieldedToOwnerTurn("gave way", cut_error="ReadError")  # the cut, once Ollama loaded the model
        return completed()

    def queued(route, send, *, after_wait=None):
        def dispatch():
            if server.posts or unsent:  # a wait in the queue, then its re-read
                server.loaded = True  # another call loaded it meanwhile, or this request's own first attempt did
                server.manifest = "sha256:another" if case == "another manifest" else server.manifest
                if case == "a tag that names no manifest":
                    server.architecture = "different-arch"  # the tag now names another model, no manifest either
                after_wait()
            return send()
        return dispatch

    server.reply = reply
    monkeypatch.setattr(mc, "limit_physical_send", queued)
    if case == "its own load":
        assert chat(window=0)[0]["content"] == "391" and len(server.posts) == 2
        return
    with pytest.raises(OllamaRouteUnsettledError, match="changed while waiting"):
        chat(window=0)
    assert len(server.posts) == (0 if unsent else 1)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("case", ["a load it does not fit", "another manifest", "the owner's turn published a load"])
def test_a_request_that_gave_way_is_read_again_even_when_its_slot_is_free_at_once(install_http, monkeypatch, scope,
                                                                                case, asynchronous):
    """Review r6 (Б1), through the real queue (``model_concurrency.limit_physical_send``), Auto, prepared cold: the
    first attempt loads the model and gives way, and the owner's turn is over before it comes back, so its slot is free
    at once. Its preparation still predates that turn, so it is read again as after a wait in line
    (``llm_ollama._native_send``'s ``confirm``) before it goes: a load it does not fit and another manifest hold it as
    changed while waiting; the load its own attempt made, which the owner's turn published meanwhile, carries it, and
    the answer keeps that load's statement."""
    from ouroboros import llm_ollama
    from ouroboros.llm_ollama_policy import record_window
    from ouroboros.llm_ollama_wire import OllamaRouteUnsettledError

    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "")  # a local engine: one request at a time
    server = install_http(_LocalOllama(window=64 if case == "a load it does not fit" else 80_000))
    target, loads = dict(TARGET), []
    send_load = llm_ollama._send_load_sequence

    def observe_load(*args, **kwargs):
        loads.append(args[3] if len(args) > 3 else kwargs["previous_load"])
        return send_load(*args, **kwargs)

    monkeypatch.setattr(llm_ollama, "_send_load_sequence", observe_load)

    def reply(_body):
        if len(server.posts) == 1:  # the cut, once Ollama loaded the model for this request
            if case == "another manifest":
                server.manifest = "sha256:another"
            elif case == "the owner's turn published a load":
                record_window(dict(TARGET), 80_000, requested=0)
            raise YieldedToOwnerTurn("gave way", cut_error="ReadError")
        return completed()

    server.reply = reply
    with ua.usage_scope(scope):
        assert llm_ollama.is_ollama(target, before_send=True)
        if case == "the owner's turn published a load":
            message, usage = chat(target=target, window=0, asynchronous=asynchronous)
            assert message["content"] == "391" and len(server.posts) == 2 and loads == [0, 80_000]
            assert usage["ollama_context"]["loaded"] == 80_000 and usage["ollama_load_statement"][1] is not None
            return
        with pytest.raises(OllamaRouteUnsettledError, match="changed while waiting"):
            chat(target=target, window=0, asynchronous=asynchronous)
    assert len(server.posts) == 1 and loads == [0]


@pytest.mark.parametrize("asynchronous", [False, True])
def test_a_compatible_send_that_gave_way_reads_its_route_again_before_its_cut(monkeypatch, scope, asynchronous):
    """Review r6 (Б1) on the OpenAI-compatible route: the send after a yield, its slot free at once, reads its route
    again (``llm_ollama.limit_compatible_send``'s ``after_wait``) before its cut is bound, as a send that waited in
    line does: that read occupies no engine, and a cut reaching it would rewrite its own refusal as the yield."""
    from ouroboros import llm_ollama, llm_ollama_guard

    for name in ("execute_physical_attempt_async", "execute_physical_attempt"):
        monkeypatch.setattr(llm_attempt, name, functools.partial(getattr(ua, name), extractor=_extract))
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "1")
    reads, sent = [], []
    monkeypatch.setattr(llm_ollama, "_read_verdict", lambda target, resolve: (
        reads.append(net_transport._SEND_CUT.get()) or ("", "")))
    target = {"provider": "openai-compatible", "base_url": "http://127.0.0.1:8080/v1",
              "usage_model": "openai-compatible::m", "ollama_checked": True}
    llm_ollama_guard.note_check(target, "llama.cpp")  # a local engine, as an earlier send's own check identified it
    assert mc.stated_local_engine(target)
    request = ua.AttemptRequest(model="m", provider="openai-compatible", reservation_usd=.2)

    def send():
        sent.append(net_transport._SEND_CUT.get())
        if len(sent) == 1:  # its connection, shut by the owner's call arriving
            near, far = socket.socketpair()
            try:
                sent[0].record(near)
                sent[0].cut()
                raise ConnectionError(f"connection shut ({near.recv(1)!r})")
            finally:
                near.close()
                far.close()
        return {"answer": "ok"}

    async def send_async():
        return send()

    with ua.usage_scope(scope):
        if asynchronous:
            answer = asyncio.run(llm_attempt._execute_candidate_async(
                request, llm_ollama.limit_compatible_send(target, send_async, None), None))
        else:
            answer = llm_attempt._execute_candidate(request, llm_ollama.limit_compatible_send(target, send, None), None)
    assert answer == {"answer": "ok"} and len(sent) == len(reads) == 2
    assert reads[1] is None, "the read after the yield ran inside the send's cut"
    assert reads[0] is None, "the read before the first send ran inside its cut"  # review r6 (Б2)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_the_reads_around_a_native_chat_take_no_part_in_its_cut(install_http, asynchronous):
    """Review r6 (Б2): ``/api/ps`` read around a refusal or after an answer (``llm_ollama._read_window``) occupies no
    engine, so the cut bound to the send that makes it records none of its connections."""
    from ouroboros import llm_ollama

    fake, seen = OllamaHTTP(), []
    install_http(lambda request: seen.append(net_transport._SEND_CUT.get()) or fake(request))
    with net_transport.send_cut_scope(net_transport.SendCut()):
        if asynchronous:
            async def read():
                async with httpx.AsyncClient() as client:
                    return await llm_ollama._read_window_async(client, dict(TARGET))

            loaded = asyncio.run(read())
        else:
            with httpx.Client() as client:
                loaded = llm_ollama._read_window(client, dict(TARGET))
    assert loaded == 80_000 and seen == [None]


def test_a_refusal_the_server_gave_stays_its_own_when_the_owners_call_arrives_while_its_send_reads_beside_it(
        tmp_path, monkeypatch, scope):
    """Review r6 (Б2), end to end on a loopback native Ollama: a background send's chat is refused (HTTP 400, its
    prompt over the context) and a call of a turn the owner awaits arrives while that send reads ``/api/ps`` beside it.
    The read occupies no engine and the refused connection is already closed, so the cut severs nothing: the refusal
    reaches its caller as it was, and Ollama saw one chat."""
    from ouroboros import capability_evidence as ce, llm_ollama

    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path / "capability-evidence")
    awaited = contextvars.ContextVar("owner_awaits", default=False)
    monkeypatch.setattr(mc, "_owner_awaits", lambda: awaited.get())
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "")
    fake, chats, reading, arrived, outcome = _LocalOllama(), [], threading.Event(), threading.Event(), {}
    fake.loaded = True
    cut = net_transport.SendCut.cut
    monkeypatch.setattr(net_transport.SendCut, "cut", lambda self: (cut(self), arrived.set()))

    class Refusing(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _answer(self):
            body = self.rfile.read(int(self.headers.get("content-length") or 0))
            if self.path == "/api/chat":
                chats.append(body)
                reply = httpx.Response(400, json={"error": "prompt length 91855 exceeds context length 80128"})
            else:
                if self.path == "/api/ps" and chats and not reading.is_set():  # the read beside the refusal
                    reading.set()
                    arrived.wait(20)  # the owner's call arrives (the background send's cut) while it is open
                reply = fake(httpx.Request(self.command, f"http://127.0.0.1{self.path}", content=body))
            self.send_response(reply.status_code)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(reply.content)))
            self.end_headers()
            self.wfile.write(reply.content)

        do_GET = do_POST = _answer

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Refusing)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}/v1"

    def background():
        target = {**TARGET, "base_url": base_url}
        try:
            with ua.usage_scope(scope):
                assert llm_ollama.is_ollama(target, before_send=True)
                outcome["background"] = llm_ollama.chat_ollama(
                    target, [{"role": "user", "content": "a long read"}], None, "high", 64, "auto", window=0)
        except BaseException as error:  # the test reads it
            outcome["background"] = error

    def owner():
        awaited.set(True)
        route = {**TARGET, "base_url": base_url, "ollama_record": {"protocol": "ollama", "local_model": True}}
        with mc.model_call_slot(route["usage_model"], False, route=route):
            outcome["owner"] = "its slot"

    try:
        background_thread = threading.Thread(target=background, name="background")
        background_thread.start()
        assert reading.wait(30)
        owner_thread = threading.Thread(target=owner, name="owner")
        owner_thread.start()
        owner_thread.join(30)
        background_thread.join(30)
    finally:
        server.shutdown()
    refusal = outcome["background"]
    assert isinstance(refusal, httpx.HTTPStatusError) and refusal.response.status_code == 400, refusal
    assert arrived.is_set() and outcome["owner"] == "its slot" and len(chats) == 1


@pytest.mark.parametrize("unconfirmed", [False, True], ids=["cloud-confirmed", "show-unavailable"])
def test_a_queued_send_without_fresh_locality_is_not_cut_for_the_owner(tmp_path, monkeypatch, scope,
                                                                    install_http, unconfirmed):
    """A full-catalogue native Ollama send waits in the local engine's queue, and
    meanwhile its tag comes to select a cloud model with the old runner still listed. The tag's own read is cloud
    or unavailable: a call to another local model cannot cut and resend this request."""
    import contextlib

    from ouroboros import config, llm_ollama
    from ouroboros.utils import atomic_write_json
    from tests._ollama import MESSAGES, TOOLS

    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "")  # a local engine: one request at a time
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    atomic_write_json(tmp_path / "settings.json", {})
    mc.reset_for_tests()
    local = {"model_info": {"general.architecture": "qwen35", "qwen35.context_length": 131072},
             "capabilities": ["completion", "tools"], "manifests": [{"digest": "sha256:local", "selected": True}]}
    shown, reads = dict(local), []
    target = dict(TARGET)
    sends, held, sending, tried, outcome = [], [], threading.Event(), threading.Event(), {}
    cut = net_transport.SendCut.cut
    monkeypatch.setattr(net_transport.SendCut, "cut", lambda self: (cut(self), tried.set()))

    def ollama(request):
        path = request.url.path
        digest = shown["manifests"][0]["digest"]
        if path == "/api/show":
            reads.append(digest)
            if unconfirmed and digest == "sha256:cloud":
                return httpx.Response(503, json={"error": "no statement"})
            return httpx.Response(200, json=shown)
        if path == "/api/ps":
            return httpx.Response(200, json={"models": [
                {"name": "mock-model", "digest": "sha256:local", "context_length": 80_000}]})
        if path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.16"})
        assert path == "/api/chat" and request.method == "POST"
        sends.append((mc.stated_local_engine(target), json.loads(request.content)))
        if len(sends) > 1:
            return httpx.Response(200, json=completed())  # counted if incorrectly sent a second time
        near, far = socket.socketpair()
        held.append(far)
        try:
            if (bound := net_transport._SEND_CUT.get()) is not None:
                bound.record(near)  # as ``cuttable_transport`` records the connection it opens
            sending.set()
            near.settimeout(30)
            if near.recv(1) == b"":
                raise ConnectionError("its connection was shut")
            return httpx.Response(200, json=completed())
        finally:
            near.close()

    def background():
        try:
            with ua.usage_scope(scope):
                message, _ = chat(target=target, messages=MESSAGES, tools=TOOLS, tools_optional=True)
                outcome["background"] = message["content"]
        except BaseException as error:  # the test reads it
            outcome["background"] = error

    install_http(ollama)
    assert llm_ollama.is_ollama(target, before_send=True) and mc.stated_local_engine(target)
    other = {**target, "resolved_model": "another-local-model", "usage_model": "openai-compatible::another",
             "ollama_record": {"protocol": "ollama", "local_model": True}}  # another local model of that server

    def owner_again():
        with mc.owner_action_calls(), mc.model_call_slot(other["usage_model"], route=other):
            outcome["owner"] = "its slot"

    queue, worker = tmp_path / "state" / "model_concurrency", threading.Thread(target=background, name="background")
    with mc.owner_action_calls(), mc.model_call_slot(other["usage_model"], route=other):  # the owner's turn holds it
        worker.start()
        until = time.monotonic() + 30
        while not list(queue.glob("*/*.ticket")) and time.monotonic() < until:
            time.sleep(0.01)
        assert list(queue.glob("*/*.ticket")), "the background send never waited in line"
        assert reads == ["sha256:local"] and not sends  # existing runner's ordinary request needed no extra show
        shown.update(remote_host="https://ollama.com:443", remote_model="mock-model",
                     manifests=[{"digest": "sha256:cloud", "selected": True}])
    assert sending.wait(30)
    again = threading.Thread(target=owner_again, name="owner")
    again.start()
    try:
        assert tried.wait(30)  # the owner's next call waits, and the holder's watch asks for its cut
        with contextlib.suppress(OSError):
            held[0].sendall(b"x")  # the cloud answer arrives
    finally:
        worker.join(30)
        again.join(30)
        for sock in held:
            sock.close()
    assert outcome == {"background": "391", "owner": "its slot"}, outcome
    assert reads == ["sha256:local", "sha256:cloud"]
    [(local_engine, post)] = sends
    assert not local_engine and post["tools"][0]["function"]["name"] == TOOLS[0]["function"]["name"]
    [row] = attempt_rows_in_start_order(tmp_path)
    assert row["state"] == "settled" and row.get("settle_reason") != YieldedToOwnerTurn.code
    mc.reset_for_tests()


def _native_ollama():
    """``_LocalOllama`` on a loopback socket: the first chat asking to hold loads its model and computes until its
    client leaves (recorded in ``held``); every other request is the fake's own answer."""
    fake, held, holding = _LocalOllama(), [], threading.Event()

    class Native(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _answer(self):
            body = self.rfile.read(int(self.headers.get("content-length") or 0))
            if self.path == "/api/chat" and b"HOLD-UNTIL-CUT" in body and not holding.is_set():
                fake.loaded = True  # Ollama loads the model for the request it starts
                holding.set()
                held.append(_until_gone(self.connection))
                return
            reply = fake(httpx.Request(self.command, f"http://127.0.0.1{self.path}", content=body))
            self.send_response(reply.status_code)
            self.send_header("content-type", reply.headers.get("content-type", "application/json"))
            self.send_header("content-length", str(len(reply.content)))
            self.end_headers()
            self.wfile.write(reply.content)

        do_GET = do_POST = _answer

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Native)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, fake, held, holding


@pytest.mark.parametrize("asynchronous", [False, True])
def test_a_cold_native_ollama_background_send_that_gave_way_goes_again_and_is_answered(tmp_path, monkeypatch, scope,
                                                                                       asynchronous):
    """Auto on native Ollama with the model not loaded: a background call's own send loads it and computes; a call of
    a turn the owner awaits arrives, the background send gives way and the owner's call is answered. The model going
    from cold to the load that send itself made is no change of the route: re-read after the wait (the same manifest,
    a load the prepared request fits), the same request goes again under that load and is answered, with no provider
    error. Its first attempt is one yielded attempt; the answered one settles as usual."""
    from ouroboros import capability_evidence as ce, llm_ollama

    server, fake, held, holding = _native_ollama()
    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path / "capability-evidence")
    awaited = contextvars.ContextVar("owner_awaits", default=False)
    monkeypatch.setattr(mc, "_owner_awaits", lambda: awaited.get())
    monkeypatch.setenv("OUROBOROS_MODEL_MAX_CONCURRENCY", "")
    base_url, outcome = f"http://127.0.0.1:{server.server_address[1]}/v1", {}

    def call(name, text):
        awaited.set(name == "owner")
        target = {**TARGET, "base_url": base_url}
        kwargs = dict(target=target, messages=[{"role": "user", "content": text}], tools=None, reasoning_effort="high",
                      max_tokens=64, tool_choice="auto", window=0)
        try:
            with ua.usage_scope(scope):
                assert llm_ollama.is_ollama(target, before_send=True)
                message, _usage = (asyncio.run(llm_ollama.chat_ollama_async(**kwargs)) if asynchronous
                                   else llm_ollama.chat_ollama(**kwargs))
            outcome[name] = message["content"]
        except BaseException as error:  # pragma: no cover - reported to the test
            outcome[name] = error

    try:
        background = threading.Thread(target=call, args=("background", "HOLD-UNTIL-CUT: a long read"), name="background")
        background.start()
        assert holding.wait(30)
        owner = threading.Thread(target=call, args=("owner", "How many days are in a week?"), name="owner")
        owner.start()
        owner.join(30)
        background.join(30)
    finally:
        server.shutdown()
    assert outcome == {"owner": "391", "background": "391"}
    assert held and held[0] is not None and held[0] < 10  # the server saw the background's client leave
    assert [post["messages"][-1]["content"][:14] for post in fake.posts] == ["How many days ", "HOLD-UNTIL-CUT"]
    rows = attempt_rows_in_start_order(tmp_path)
    assert [row["state"] for row in rows] == ["settled"] * 3 and not any(row.get("physical_failure") for row in rows)
    assert [row.get("settle_reason") == "yielded_to_owner_turn" for row in rows] == [True, False, False]
    [cut] = [event for event in _events(tmp_path) if event["type"] == "llm_call_yielded"]
    assert cut["physical_attempt_id"] == rows[0]["attempt_id"]  # #5181 item 5: the cut send's own time, as its row's
    assert cut["duration_ms"] >= 0 and rows[0]["duration_ms"] == cut["duration_ms"]
