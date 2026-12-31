"""#572: local and GigaChat sends get the caller's bounds left at each actual request.

Real ``LLMClient`` preparation, accounting and SDK request objects. The GigaChat
library builds its own HTTP clients and timeouts; only its network transport is
an in-memory fake (or, once, a loopback socket). The clock is controlled.
"""
from __future__ import annotations

import contextvars
import errno
import json
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import deadline_utils, model_wait, observability
from ouroboros import usage_accounting as ua
from ouroboros.llm import LLMClient
from ouroboros.llm_attempt import PhysicalDispatchInterrupted
from tests._proxies import behind_a_proxy
from tests._usage_store_testing import ledger_rows

MESSAGES = [{"role": "user", "content": "hello"}]
GIGA = "gigachat::GigaChat-2"
CREDENTIALS = "Y3JlZGVudGlhbHM="  # base64, so the library logs no format warning
PHASES = ("connect", "read", "write", "pool")
DEFAULT = 2700.0  # OUROBOROS_LLM_TRANSPORT_READ_TIMEOUT_SEC, as on every other route


def phases(value):
    return dict.fromkeys(PHASES, value)


def completion(content="ok"):
    return {"choices": [{"message": {"role": "assistant", "content": content}, "index": 0, "finish_reason": "stop"}],
            "created": 1, "model": "GigaChat-2", "object": "chat.completion",
            "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}}


@pytest.fixture
def env(tmp_path, monkeypatch):
    import os
    import ouroboros.request_wire_contract as wire

    for name in list(os.environ):
        if name.upper().startswith("GIGACHAT_"):
            monkeypatch.delenv(name)
    now = [100.0]
    monkeypatch.setattr(deadline_utils, "utc_now", lambda: datetime.fromtimestamp(now[0], timezone.utc))
    monkeypatch.setattr(deadline_utils, "time", SimpleNamespace(time=lambda: now[0]))  # epoch deadlines
    monkeypatch.setattr(model_wait, "monotonic_now", lambda slot=None: now[0])
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    monkeypatch.setattr(wire, "canonical_wire_evidence_root", lambda: tmp_path)
    monkeypatch.setattr(ua, "estimate_cost_optional", lambda *a, **k: 0.0)
    with ua.usage_scope(ua.UsageScope(drive_root=tmp_path, task_id="send-task", root_task_id="send-task")):
        yield SimpleNamespace(root=tmp_path, now=now)


def spend_preparation(monkeypatch, env, seconds):
    """Preparation (the durable pre-send candidate record) takes ``seconds`` of the window."""
    original = observability.persist_physical_candidate

    def persist(*args, **kwargs):
        result = original(*args, **kwargs)
        env.now[0] += seconds
        return result

    monkeypatch.setattr(observability, "persist_physical_candidate", persist)


def gigachat_network(monkeypatch, env, chat_statuses=(), latency=None, on_chat=None, content="ok", on_auth=None):
    """Swap only the library's network transport; record every request it starts.

    ``env.now`` is the controlled clock; ``latency`` is simulated server time per
    request kind; ``on_chat`` may spend more or fail a chat request after it was sent.
    """
    import gigachat.client as library

    seen, statuses = [], iter(chat_statuses)

    def respond(request):
        kind = "auth" if request.url.path.endswith("/oauth") else "chat"
        seen.append(SimpleNamespace(kind=kind, timeout=request.extensions["timeout"], body=request.content))
        env.now[0] += (latency or {}).get(kind, 0)
        if kind == "auth":
            if on_auth is not None:
                on_auth()
            return httpx.Response(200, json={"access_token": "fresh", "expires_at": 4_102_444_800_000})
        if on_chat is not None:
            on_chat(request.extensions["timeout"]["read"])
        if isinstance(status := next(statuses, 200), httpx.Response):
            return status
        return httpx.Response(status, json=completion(content) if status == 200 else {"status": status, "message": "no"})

    for name in ("_get_kwargs", "_get_auth_kwargs"):
        original = getattr(library, name)
        monkeypatch.setattr(library, name, lambda settings, original=original: {
            **original(settings), "transport": httpx.MockTransport(respond)})
    return seen


def gigachat_client(monkeypatch, *, stale_token=False):
    target = {"provider": "gigachat", "resolved_model": "GigaChat-2", "usage_model": GIGA,
              "api_key": CREDENTIALS, "base_url": "https://giga.test/api/v1"}
    if stale_token:
        target["access_token"] = "stale"  # believed usable: the first chat answers 401
    client = LLMClient(api_key="unused")
    monkeypatch.setattr(client, "_resolve_remote_target", lambda model: dict(target))
    return client


def call(client, **kwargs):
    kwargs = {"messages": MESSAGES, "model": GIGA, "max_tokens": 64, **kwargs}
    return client.chat(**kwargs)


def local_client(monkeypatch, create):
    """A local lane whose SDK ``create`` is ``create``; nothing is measured on a server."""
    from importlib import import_module

    monkeypatch.setattr(import_module("ouroboros.local_model"), "get_manager",
                        lambda: SimpleNamespace(serving_context_evidence=lambda: {}))
    client = LLMClient(api_key="unused")
    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(client, "_get_local_client", lambda: sdk)
    return client


def local_answer(content="ok"):
    from ouroboros.llm_stream import AssembledResponse

    return AssembledResponse({"id": "local", "choices": [{"message": {"role": "assistant", "content": content},
                                                          "finish_reason": "stop"}],
                              "usage": {"prompt_tokens": 5, "completion_tokens": 1, "cost": 0}})


def test_each_library_request_gets_the_window_left_when_it_starts(env, monkeypatch):
    """The rejected chat, the re-authentication and the re-sent bytes each start later."""
    seen = gigachat_network(monkeypatch, env, chat_statuses=[401, 200], latency={"chat": 1, "auth": 2})
    message, _usage = call(gigachat_client(monkeypatch, stale_token=True), caller_deadline_ts=110)

    assert message["content"] == "ok"
    assert [(item.kind, item.timeout) for item in seen] == [
        ("chat", phases(10)), ("auth", phases(9)), ("chat", phases(7))]
    assert seen[0].body == seen[2].body  # the library re-sends the same sealed bytes
    assert [row["state"] for row in ledger_rows(env.root)] == ["settled"]  # one accounted attempt


@pytest.mark.parametrize("spent_during", ["chat", "auth"])
def test_a_window_spent_before_the_401_resend_refuses_it_before_its_bytes(env, monkeypatch, spent_during):
    seen = gigachat_network(monkeypatch, env, chat_statuses=[401, 200], latency={spent_during: 11})
    with pytest.raises(PhysicalDispatchInterrupted) as refused:
        call(gigachat_client(monkeypatch, stale_token=True), caller_deadline_ts=110)

    assert refused.value.control_reason == "deadline"
    # The only chat bytes sent were answered 401: generation never started, nothing is resent.
    assert [item.kind for item in seen] == (["chat", "auth"] if spent_during == "auth" else ["chat"])
    assert [row["state"] for row in ledger_rows(env.root)] == ["released"]


@pytest.mark.parametrize(("stale_token", "window_spent", "kinds"), [
    pytest.param(True, False, ["chat"], id="cached-token"),
    pytest.param(True, True, ["chat"], id="window-spent-after-post"),
    pytest.param(False, False, ["auth", "chat"], id="initial-oauth"),
])
def test_gigachat_one_send_keeps_first_401(env, monkeypatch, stale_token, window_spent, kinds):
    from ouroboros.transport_custody import attempt_end_known, single_physical_send

    seen = gigachat_network(monkeypatch, env, chat_statuses=[401, 200],
                            latency={"chat": 11} if window_spent else None)
    claims = []
    with single_physical_send(claims.append), pytest.raises(httpx.HTTPStatusError) as refusal:
        call(gigachat_client(monkeypatch, stale_token=stale_token), caller_deadline_ts=110)

    assert [item.kind for item in seen] == kinds
    assert refusal.value.response.status_code == 401
    capture = refusal.value.physical_attempt_capture
    [claim] = claims
    [row] = ledger_rows(env.root)
    assert capture.attempt_id == claim.attempt_id == row["attempt_id"]
    assert capture.provider_status_code == 401 and attempt_end_known(capture, refusal.value)
    assert row["state"] == "unresolved" and row.get("cost_usd") is None


def test_gigachat_one_send_keeps_a_first_401_and_the_symbol_of_the_reset_that_cut_its_body(env, monkeypatch):
    from ouroboros.transport_custody import single_physical_send

    class CutBody(httpx.SyncByteStream):
        def __iter__(self):
            raise httpx.ReadError("fixture words") from OSError(errno.ECONNRESET, "fixture words")
            yield b""

    seen = gigachat_network(monkeypatch, env, chat_statuses=[httpx.Response(401, stream=CutBody())])
    with single_physical_send(lambda _claim: None), pytest.raises(httpx.HTTPStatusError) as refusal:
        call(gigachat_client(monkeypatch, stale_token=True))

    assert [item.kind for item in seen] == ["chat"]
    assert refusal.value.response.status_code == 401 and "fixture words" not in str(refusal.value)
    [row] = ledger_rows(env.root)
    assert row["state"] == "unresolved" and refusal.value.physical_attempt_capture.provider_status_code == 401
    assert row["network_error"] == "ECONNRESET" and "fixture words" not in json.dumps(row, default=str)


def test_gigachat_reuses_one_cached_client_across_varying_timeouts(env, monkeypatch):
    """One client and token serve shrinking timeouts and then the route default (the SDK alone gives only 30 s)."""
    # A hash directory gives each new client a fresh context. Its identity must still allow client reuse.
    monkeypatch.delenv("OUROBOROS_EXTRA_CA_BUNDLE", raising=False)
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.setenv("SSL_CERT_DIR", str(env.root))
    seen = gigachat_network(monkeypatch, env)
    client = gigachat_client(monkeypatch)
    for timeout in (120.0, 60.0, 15.0, None):
        call(client, timeout=timeout)

    assert len(client._gigachat_clients) == 1
    assert [(item.kind, item.timeout) for item in seen] == [
        ("auth", phases(120.0)),
        ("chat", phases(120.0)),
        ("chat", phases(60.0)),
        ("chat", phases(15.0)),
        ("chat", phases(DEFAULT)),
    ]
    assert [row["state"] for row in ledger_rows(env.root)] == ["settled"] * 4


def test_library_requests_outside_an_accounted_send_keep_their_timeout(env, monkeypatch):
    def lost(_timeout):
        raise httpx.ReadTimeout("no answer")

    seen = gigachat_network(monkeypatch, env, on_chat=lost)
    client = gigachat_client(monkeypatch)
    with pytest.raises(httpx.ReadTimeout):
        call(client, timeout=15.0)
    library = client._get_gigachat_client(client._resolve_remote_target(GIGA))
    library._access_token = None
    with model_wait.calendar_scope(datetime.fromtimestamp(102, timezone.utc).isoformat()):
        library.get_token()  # after the failed send: its own 15 s ended with it
    assert [(item.kind, item.timeout) for item in seen] == [
        ("auth", phases(15.0)), ("chat", phases(15.0)), ("auth", phases(DEFAULT))]


@pytest.mark.parametrize("late_401", [False, True])
def test_concurrent_calls_through_one_cached_client_keep_their_own_bounds(env, monkeypatch, late_401):
    """Two socket timeouts overlap. A deadline further narrows the first call's resend after its 401."""
    import gigachat.client as library

    barrier, seen, first = threading.Barrier(2, timeout=10), [], set()
    retried = threading.Event()

    def respond(request):
        if request.url.path.endswith("/oauth"):
            seen.append(("auth", request.extensions["timeout"]))
            env.now[0] += 2 if first else 0  # the bounded call's re-authentication takes 2 s
            generation = "fresh" if first else "initial"
            return httpx.Response(200, json={"access_token": generation, "expires_at": 4_102_444_800_000})
        who = json.loads(request.content)["messages"][-1]["content"]
        seen.append((who, request.extensions["timeout"]))
        if who != "warm-up" and who not in first:
            first.add(who)
            assert request.headers["Authorization"] == "Bearer initial"
            barrier.wait()  # both calls' first requests are in flight on the shared client together
            if who == "bounded" or late_401:
                if who != "bounded":
                    assert retried.wait(10)  # the first call already refreshed the rejected token
                return httpx.Response(401, json={"status": 401, "message": "token expired"})
        elif who != "warm-up":
            assert request.headers["Authorization"] == "Bearer fresh"
            retried.set()
        return httpx.Response(200, json=completion())

    for name in ("_get_kwargs", "_get_auth_kwargs"):
        original = getattr(library, name)
        monkeypatch.setattr(library, name, lambda settings, original=original: {
            **original(settings), "transport": httpx.MockTransport(respond)})
    client, answers = gigachat_client(monkeypatch), {}
    client.chat([{"role": "user", "content": "warm-up"}], GIGA, max_tokens=64)  # one OAuth token for both

    def ask(text, **bounds):
        answers[text] = client.chat([{"role": "user", "content": text}], GIGA, max_tokens=64, **bounds)[0]["content"]

    threads = [threading.Thread(target=contextvars.copy_context().run, args=(ask, "bounded"),
                                kwargs={"timeout": 9, "caller_deadline_ts": 110}),
               threading.Thread(target=contextvars.copy_context().run, args=(ask, "socket-only"),
                                kwargs={"timeout": 27})]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)

    assert answers == {"bounded": "ok", "socket-only": "ok"}
    assert seen[:2] == [("auth", phases(DEFAULT)), ("warm-up", phases(DEFAULT))]
    assert sorted(seen[2:4], key=lambda item: item[0]) == [("bounded", phases(9)), ("socket-only", phases(27))]
    retries = [("auth", phases(9)), ("bounded", phases(8))]
    assert seen[4:] == retries + ([("socket-only", phases(27))] if late_401 else [])
    assert len(client._gigachat_clients) == 1
    assert [row["state"] for row in ledger_rows(env.root)] == ["settled"] * 3


@pytest.mark.parametrize("reason", ["deadline", "cancelled"])
def test_a_sender_can_leave_while_another_is_refreshing_the_token(env, monkeypatch, reason):
    """Hold the SDK's OAuth request after a 401 until its sibling has left the token lock queue."""
    from concurrent.futures import ThreadPoolExecutor

    from ouroboros.llm_gigachat import _ACCOUNTED_TIMEOUT

    refreshing, resume = threading.Event(), threading.Event()

    def stall():
        refreshing.set()
        assert resume.wait(10)

    seen = gigachat_network(monkeypatch, env, chat_statuses=[401, 200], on_auth=stall)
    client = gigachat_client(monkeypatch, stale_token=True)
    control = model_wait.dispatch_control_reason
    polls = 0

    def check(*args, **kwargs):
        nonlocal polls
        if refreshing.is_set() and _ACCOUNTED_TIMEOUT.get() is not None:  # inside the second SDK call
            polls += 1
            if polls == 2:
                if reason == "cancelled":
                    return reason
                env.now[0] = 101  # send cutoff, with nine seconds left on the read clock
        return control(*args, **kwargs)

    monkeypatch.setattr(model_wait, "dispatch_control_reason", check)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(contextvars.copy_context().run, call, client, timeout=45)
        try:
            assert refreshing.wait(10)
            with pytest.raises(PhysicalDispatchInterrupted) as refused:
                call(client, timeout=3, caller_dispatch_deadline_ts=101, caller_deadline_ts=110)
            assert refused.value.control_reason == reason and not first.done()
        finally:
            resume.set()
        assert first.result(timeout=10)[0]["content"] == "ok"
    assert [(item.kind, item.timeout) for item in seen] == [
        ("chat", phases(45)), ("auth", phases(45)), ("chat", phases(45))]
    assert sorted(row["state"] for row in ledger_rows(env.root)) == ["released", "settled"]


def test_the_pinned_library_exposes_both_http_clients_to_the_hook(env, monkeypatch):
    """The hook rides private attributes, consumer-proven on the pinned 0.2.3 only: a lock bump that moves them
    must fail here instead of silently leaving library socket timeouts un-narrowed."""
    from ouroboros.llm_gigachat import _bound_library_request, _reject_single_send_401, _trace_model_post

    gigachat_network(monkeypatch, env)
    library = gigachat_client(monkeypatch)._get_gigachat_client(
        {"api_key": CREDENTIALS, "base_url": "https://giga.test/api/v1"})
    assert all(_bound_library_request in http.event_hooks["request"]
               for http in (library._client, library._auth_client))
    assert _reject_single_send_401 in library._client.event_hooks.get("response", ())
    assert _reject_single_send_401 not in library._auth_client.event_hooks.get("response", ())
    # The trace is last: a request the bound refuses must not start the facts of the one before it over.
    assert library._client.event_hooks["request"][-2:] == [_bound_library_request, _trace_model_post]
    assert _trace_model_post not in library._auth_client.event_hooks["request"]


def test_a_library_client_without_its_http_clients_is_reported_and_a_stand_in_is_not(caplog):
    from ouroboros.llm_gigachat import _bind_library_requests

    future = type("GigaChat", (), {"__module__": "gigachat.client"})()
    stand_in = type("FakeGigaChat", (), {"__module__": "tests.provider_fakes"})()
    with caplog.at_level("WARNING", logger="ouroboros.llm_gigachat"):
        assert _bind_library_requests(stand_in) is stand_in
        assert not caplog.records
        assert _bind_library_requests(future) is future
    assert "exposes 0 of 2 HTTP clients" in caplog.records[-1].getMessage()


@pytest.mark.parametrize("override", [pytest.param(33.0, id='override'), pytest.param(None, id='client-default')])
def test_local_send_narrows_its_timeout_to_the_window_left_after_preparation(env, monkeypatch, override):
    """The override, else the client's own phases, never a wider default (connect stays 5 s)."""
    from importlib import import_module

    from openai import OpenAI

    timeouts = []

    def respond(request):
        timeouts.append(request.extensions["timeout"])
        return httpx.Response(200, json={"id": "local", "object": "chat.completion", "created": 1,
                                         "model": "local-model", "choices": completion("local")["choices"],
                                         "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}})

    monkeypatch.setattr(import_module("ouroboros.local_model"), "get_manager",
                        lambda: SimpleNamespace(serving_context_evidence=lambda *, bind_endpoint=False: {}))
    spend_preparation(monkeypatch, env, 3)
    client = LLMClient(api_key="unused")
    with OpenAI(base_url="http://127.0.0.1:8799/v1", api_key="local", max_retries=0,
                http_client=httpx.Client(transport=httpx.MockTransport(respond))) as local:
        monkeypatch.setattr(client, "_get_local_client", lambda: local)
        message, _ = client.chat(messages=MESSAGES, model="local", use_local=True, max_tokens=64, timeout=override,
                                 caller_deadline_ts=110)

    assert message["content"] == "local"
    assert timeouts == [phases(7.0) if override else {**phases(7.0), "connect": 5.0}]


@pytest.mark.parametrize("lane", ["local", "gigachat"])
def test_repeated_calls_under_one_deadline_get_shrinking_windows_and_keep_prior_unknowns(
        env, monkeypatch, lane):
    """A caller's retry spends the same window; a refused late call relabels no earlier attempt."""
    sent = []

    def answer(timeout):
        sent.append(timeout)
        env.now[0] += 4 if len(sent) == 1 else 7  # the second answer ends at 111, past the bound
        if len(sent) == 1:
            raise httpx.ReadTimeout("no answer")  # dispatched: the outcome is unknown

    if lane == "local":
        client = local_client(monkeypatch, lambda **kw: answer(kw["timeout"]) or local_answer())
        kwargs = dict(model="local", use_local=True)
    else:
        gigachat_network(monkeypatch, env, on_chat=answer)
        client = gigachat_client(monkeypatch)
        kwargs = dict(model=GIGA)
    outcomes = []
    for _ in range(3):
        try:
            client.chat(MESSAGES, max_tokens=64, timeout=10, caller_deadline_ts=110, **kwargs)
            outcomes.append("answered")
        except PhysicalDispatchInterrupted as refused:
            outcomes.append(refused.control_reason)
        except httpx.ReadTimeout:
            outcomes.append("timed out")

    assert outcomes == ["timed out", "answered", "deadline"]
    assert sent == [10.0, 6.0]
    # The late call is refused before any reservation; the unknown first attempt stays unknown.
    assert [row["state"] for row in ledger_rows(env.root)] == ["unresolved", "settled"]


@pytest.mark.parametrize("lane", ["local", "gigachat"])
def test_main_projection_subtracts_the_finalization_reserve_once(env, monkeypatch, lane):
    """Main passes deadline − reserve as its calendar bound and a socket timeout from it."""
    from ouroboros.deadline_utils import main_transport_timeout_sec

    seen = gigachat_network(monkeypatch, env)
    spend_preparation(monkeypatch, env, 3)
    deadline, reserve = 120.0, 10.0
    model = GIGA if lane == "gigachat" else "local"
    kwargs = dict(caller_deadline_ts=deadline - reserve,
                  timeout=main_transport_timeout_sec(model, deadline, reserve_sec=reserve))
    assert kwargs["timeout"] == 10.0  # projected before preparation
    if lane == "gigachat":
        call(gigachat_client(monkeypatch), **kwargs)
        timeouts = [item.timeout["read"] for item in seen if item.kind == "chat"]
    else:
        timeouts = []
        client = local_client(monkeypatch, lambda **kw: timeouts.append(kw["timeout"]) or local_answer())
        client.chat(MESSAGES, model, use_local=True, max_tokens=64, **kwargs)
    # 120 − 10 − 103: neither the stale 10 s projection nor a second subtraction (4 s).
    assert timeouts == [7.0]


def test_local_safety_check_inside_a_tool_gets_the_tool_window_left(env, monkeypatch):
    """A real caller with only a relative timeout: the tool body's execution bound now reaches it."""
    from ouroboros import safety
    from ouroboros.config import get_safety_call_timeout_sec

    sent = []
    client = local_client(monkeypatch, lambda **kw: sent.append(kw["timeout"]) or local_answer(
        '{"status":"SAFE","reason":"ok"}'))
    ctx = SimpleNamespace(drive_root=env.root, task_id="send-task", task_metadata={})
    with model_wait.execution_deadline_scope(108):  # the tool worker's own window (loop_tool_execution)
        message, _ = safety._safety_model_call(
            client=client, ctx=ctx, tool_name="run_shell", light_model="local-model", use_local=True,
            call_type="safety_supervisor", user_prompt="ls", on_usage=lambda usage: None, account="")
    assert "SAFE" in message["content"]
    assert get_safety_call_timeout_sec() > 8.0 and sent == [8.0]  # was the whole safety transport ceiling


class _SlowChat(BaseHTTPRequestHandler):
    release = threading.Event()
    received = []

    def do_POST(self):  # noqa: N802 - http.server naming
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        type(self).received.append(self.path)
        type(self).release.wait(8)
        body = json.dumps(completion()).encode()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except OSError:
            pass  # the client already left at its deadline

    def log_message(self, *args):
        pass


def test_a_real_loopback_socket_wait_ends_at_the_callers_deadline(tmp_path, monkeypatch):
    """Start the short window at dispatch, so slow ledger setup cannot pass without exercising a socket."""
    from ouroboros import llm_gigachat

    execute = llm_gigachat._execute_candidate
    waits = []

    def at_dispatch(request, send, prepare):
        def timed_send():
            with deadline_utils.caller_calendar_scope(time.time() + 3, dispatch_only=False):
                started = time.monotonic()
                try:
                    return send()
                finally:
                    waits.append(time.monotonic() - started)

        return execute(request, timed_send, prepare)

    monkeypatch.setattr(llm_gigachat, "_execute_candidate", at_dispatch)
    behind_a_proxy(monkeypatch, schemes=(), exceptions="127.0.0.1")
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    monkeypatch.setattr(ua, "estimate_cost_optional", lambda *a, **k: 0.0)
    _SlowChat.release, _SlowChat.received = threading.Event(), []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _SlowChat)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    target = {"provider": "gigachat", "resolved_model": "GigaChat-2", "usage_model": GIGA, "access_token": "t",
              "base_url": f"http://127.0.0.1:{server.server_port}/api/v1", "verify_ssl_certs": False}
    client = LLMClient(api_key="unused")
    monkeypatch.setattr(client, "_resolve_remote_target", lambda model: dict(target))
    try:
        with ua.usage_scope(ua.UsageScope(drive_root=tmp_path, task_id="loopback", root_task_id="loopback")):
            with pytest.raises(httpx.ReadTimeout):
                client.chat(MESSAGES, GIGA, max_tokens=64)
    finally:
        _SlowChat.release.set()
        server.shutdown()
        server.server_close()
        thread.join(5)
    assert len(_SlowChat.received) == 1
    assert len(waits) == 1 and waits[0] < 6.0  # the server waits 8 s
    assert [row["state"] for row in ledger_rows(tmp_path)] == ["unresolved"]
