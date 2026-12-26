"""A send's host-measured time reaches the ledger bound to its own attempt, never through returned usage (#4951).

A controlled clock runs the stamping modules 750 ms past the dispatch start, so every carried time is known to be
the host's own, nonzero measurement: through JSON sends, streams, a refused send
(the Chat driver's and a direct Anthropic one's) and a late receipt, and on to ``inspect_route``. A provider's field
of the same name is never read as timing.

How far a send got (#6033) reaches the same row from a real client on a loopback server: whether its request was
written, whether an answer began and the network's own code, never an address or a word of either side.
"""

from __future__ import annotations

import contextlib
import copy
import errno
import json
import socket
import struct
import sys
import threading
import time as real_time
from types import SimpleNamespace

import pytest

from ouroboros import _usage_response, llm_stream, usage_accounting as ua
from ouroboros._usage_response import usage_from_response
from tests._openrouter_wire import (
    Rejected, WireResponse, chunk, completion, observe_route, payload, rows, run_driver, sse, target,
)
from tests._openrouter_wire import isolated as isolated

OFFSET_MS = 750


@pytest.fixture
def slow_clock(monkeypatch):
    """Stamps read a clock 750 ms past the dispatcher's: a measured duration is at least that, never zero."""
    clock = SimpleNamespace(monotonic=lambda: real_time.monotonic() + OFFSET_MS / 1000)
    monkeypatch.setattr(_usage_response, "time", clock)
    monkeypatch.setattr(llm_stream, "time", clock)


def _measured(row) -> int:
    assert OFFSET_MS <= row["duration_ms"] < OFFSET_MS + 60_000, row
    return row["duration_ms"]


def test_json_send_time_is_settled_from_its_attempt_never_from_returned_usage(isolated, slow_clock):
    spoofed = completion(usage={"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.25,
                                "duration_ms": 1, "ttft_ms": 1})
    result = run_driver(lambda **_k: spoofed, payload(), target())
    row = rows(isolated)[-1]
    assert row["state"] == "settled" and _measured(row) and "ttft_ms" not in row  # a JSON send has no first token
    usage, _cost, _final = usage_from_response(result, provider="openrouter")
    assert "duration_ms" not in usage and "ttft_ms" not in usage  # returned usage carries no timing


def test_stream_time_and_first_token_are_its_own_assembly_receipt(isolated, slow_clock):
    wire = sse(chunk({"role": "assistant", "content": "do"}), chunk({"content": "ne"}, "stop"),
               chunk({}, "stop", usage={**completion()["usage"], "duration_ms": 1, "ttft_ms": 1}))
    result = run_driver(lambda **_k: SimpleNamespace(response=WireResponse(wire)), payload(stream=True), target())
    row = rows(isolated)[-1]
    assert row["state"] == "settled" and _measured(row) and row["ttft_ms"] >= OFFSET_MS
    assert result.body["_stream_receipt"]["attempt_id"] == row["attempt_id"]
    assert "duration_ms" not in usage_from_response(result, provider="openrouter")[0]


def test_a_refused_send_keeps_its_measured_time_through_a_late_receipt(isolated, slow_clock):
    def refuse(**_k):
        raise Rejected("upstream closed", status=502)

    with pytest.raises(Exception):
        run_driver(refuse, payload(), target())
    refused = rows(isolated)[-1]
    assert refused["state"] in {"unresolved", "settled"} and _measured(refused)

    # A late receipt for the same attempt settles it; the time its send took stays the one the host measured.
    reservation = SimpleNamespace(**{key: refused[key] for key in ("attempt_id", "model", "provider")})
    late = ua.AttemptReservation(reservation.attempt_id, isolated, reservation.model, reservation.provider, None)
    ua.settle_attempt(late, {"prompt_tokens": 10, "completion_tokens": 2, "duration_ms": 1}, cost_usd=0.25,
                      cost_final=True, token_source={"_physical_timing": {"attempt_id": refused["attempt_id"],
                                                                          "duration_ms": 1}})
    settled = rows(isolated)[-1]
    assert settled["attempt_id"] == refused["attempt_id"] and settled["state"] == "settled"
    assert settled["duration_ms"] == refused["duration_ms"]  # neither the usage field nor parsed JSON replaced it


def test_a_refused_direct_anthropic_send_keeps_its_measured_time(isolated, slow_clock, monkeypatch):
    import requests

    from ouroboros.llm import LLMClient

    class Refused:  # the provider's own HTTP 400, with its error body
        status_code, reason, url = 400, "Bad Request", "https://api.anthropic.example/v1/messages"
        text = '{"type": "error", "error": {"type": "invalid_request_error", "message": "refused"}}'

        def json(self):
            return {"type": "error", "error": {"type": "invalid_request_error", "message": "refused"}}

    monkeypatch.setattr(requests, "post", lambda *_a, **_k: Refused())
    route = {"provider": "anthropic", "resolved_model": "claude-fixture", "usage_model": "anthropic/claude-fixture",
             "base_url": "https://api.anthropic.example/v1", "contract_headers": {"anthropic-version": "2023-06-01"},
             "api_key": "fixture", "default_headers": {}}
    with pytest.raises(requests.HTTPError):
        LLMClient()._chat_anthropic(route, [{"role": "user", "content": "hi"}], None, "none", 64, "auto")
    refused = rows(isolated)[-1]
    assert refused["provider"] == "anthropic" and refused["state"] in {"unresolved", "settled"} and _measured(refused)


def test_inspection_reads_the_settled_attempt_times(isolated, slow_clock, monkeypatch):
    from ouroboros.route_inspection import _empirical_route_stats

    for _ in range(2):
        run_driver(lambda **_k: completion(), payload(), target())
    stats = _empirical_route_stats(isolated, provider="openrouter", model_candidates=("vendor/test-stream",),
                                   period="24h")
    assert stats["settled_calls"] == stats["accepted_calls"] == stats["duration_samples"] == 2
    assert stats["duration_ms_p50"] >= OFFSET_MS and stats["ttft_samples"] == 0  # JSON sends: no first token
    observed = observe_route(isolated, monkeypatch, "vendor/test-stream")  # the client's GET shows the same times
    assert (observed["duration_samples"], observed["duration_ms_p50"]) == (2, stats["duration_ms_p50"])


SEND_FACTS = ("queue_ms", "request_written", "response_started", "network_error")
PRIVATE = "private-words-of-this-request"


def _facts(row) -> dict:
    return {key: row[key] for key in SEND_FACTS if key in row}


def _received(peer) -> bytes:
    if not (data := peer.recv(65536)):
        raise ConnectionError("the client left before its whole request")  # ends this connection's handler
    return data


def _read_request(peer, *, body=True) -> bytes:
    """One HTTP request off ``peer``: its head, and its whole body unless told to leave it."""
    data = b""
    while b"\r\n\r\n" not in data:
        data += _received(peer)
    head, _, rest = data.partition(b"\r\n\r\n")
    length = next(int(line.split(b":")[1]) for line in head.split(b"\r\n") if line.lower().startswith(b"content-length"))
    while body and len(rest) < length:
        rest += _received(peer)
    return rest


def _reset(peer) -> None:
    """Close with a TCP reset, as a dropped route answers, instead of an orderly end."""
    peer.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER,
                    struct.pack("hh" if sys.platform == "win32" else "ii", 1, 0))


def _reply(body: dict, *, headers="", length=None) -> bytes:
    raw = json.dumps(body).encode()
    return (f"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {length or len(raw)}\r\n"
            f"{headers}connection: close\r\n\r\n").encode() + raw


def _moved(peer, location="/v1/other") -> None:
    _read_request(peer)
    peer.sendall(f"HTTP/1.1 307 Moved\r\nlocation: {location}\r\ncontent-length: 0\r\nconnection: close\r\n\r\n".encode())


@contextlib.contextmanager
def _refusing_port():
    """A loopback port that refuses while the block runs: the client's end of an open connection, which the system gives
    to nobody else and where nothing listens. macOS lets a connection to a port that is only bound time out."""
    with socket.create_server(("127.0.0.1", 0)) as listener, socket.create_connection(listener.getsockname()) as held:
        yield held.getsockname()[1]


@contextlib.contextmanager
def _server(*answers):
    """A loopback server: each connection in turn goes to the next of ``answers`` and is closed after it. Leaving the
    block ends the wait for a client that never came, and its thread, before the listener closes."""
    stop = threading.Event()

    def accepted(listener):
        while not stop.is_set():
            with contextlib.suppress(TimeoutError):
                return listener.accept()[0]

    with socket.create_server(("127.0.0.1", 0)) as listener:
        listener.settimeout(0.05)

        def serve():
            for answer in answers:
                if (peer := accepted(listener)) is None:
                    return
                with peer, contextlib.suppress(OSError):
                    peer.settimeout(20)
                    answer(peer)

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        try:
            yield listener.getsockname()[1]
        finally:
            stop.set()
            thread.join(30)  # longer than any wait of an answer
    assert not thread.is_alive()


def _sdk_send(port, *, text=PRIVATE, stream=False, answered=None):
    """One accounted send of the production SDK client to the loopback server; ``answered`` is set at its headers."""
    from ouroboros.llm import LLMClient

    client = LLMClient(api_key="fixture")._get_remote_client({**target(), "base_url": f"http://127.0.0.1:{port}/v1"})
    if answered is not None:
        client._client.event_hooks["response"].append(lambda _response: answered.set())

    def send():
        reply = client.chat.completions.create(model="m", messages=[{"role": "user", "content": text}], stream=stream)
        return [part.model_dump() for part in reply][-1] if stream else reply.model_dump()

    return ua.execute_physical_attempt(ua.AttemptRequest(model="m", provider="test", reservation_usd=.2), send)


def test_a_send_reset_after_its_whole_request_says_written_and_unanswered_with_the_code(isolated):
    def answer(peer):
        _read_request(peer)
        _reset(peer)

    with _server(answer) as port, pytest.raises(Exception):
        _sdk_send(port)
    row = rows(isolated)[-1]
    assert row["state"] == "unresolved"
    assert _facts(row) == {"request_written": True, "response_started": False, "network_error": "ECONNRESET"}


def test_a_peer_that_leaves_during_a_large_upload_says_unwritten_with_the_code(isolated):
    def answer(peer):
        _read_request(peer, body=False)
        _reset(peer)

    with _server(answer) as port, pytest.raises(Exception):
        _sdk_send(port, text="x" * 30_000_000)
    facts = _facts(rows(isolated)[-1])
    code = facts.pop("network_error")
    assert facts == {"request_written": False, "response_started": False}
    assert code in {"ECONNRESET", "EPIPE", "EPROTOTYPE", "ECONNABORTED"}  # the kernel's word for the same end


def test_a_failed_write_keeps_its_code_though_the_client_goes_on_to_read(isolated, monkeypatch):
    """httpcore drops a write's error and reads; an orderly end there leaves the final error without any code."""
    from httpcore import WriteError
    from httpcore._backends.sync import SyncStream
    from ouroboros.net_transport import network_error_code

    write = SyncStream.write

    def failing(self, buffer, timeout=None):
        if PRIVATE.encode() in buffer:
            raise WriteError(PRIVATE) from BrokenPipeError(32, PRIVATE)
        return write(self, buffer, timeout)

    monkeypatch.setattr(SyncStream, "write", failing)
    with _server(lambda peer: _read_request(peer, body=False)) as port, pytest.raises(Exception) as raised:
        _sdk_send(port)
    assert network_error_code(raised.value) == ""
    assert _facts(rows(isolated)[-1]) == {"request_written": False, "response_started": False, "network_error": "EPIPE"}


@pytest.mark.parametrize("stream", [False, True])
def test_a_drop_after_the_headers_says_both_and_no_first_token(isolated, stream):
    answered = threading.Event()

    def answer(peer):
        _read_request(peer)
        peer.sendall(_reply({}, length=4096))
        assert answered.wait(20)  # a reset can discard what its peer has not read yet
        _reset(peer)

    with _server(answer) as port, pytest.raises(Exception):
        _sdk_send(port, stream=stream, answered=answered)
    row = rows(isolated)[-1]
    assert _facts(row) == {"request_written": True, "response_started": True, "network_error": "ECONNRESET"}
    assert "ttft_ms" not in row


def test_a_refused_connection_shows_no_request_at_all(isolated):
    with _refusing_port() as port, pytest.raises(Exception):
        _sdk_send(port)
    row = rows(isolated)[-1]
    assert row["state"] == "released" and _facts(row) == {"network_error": "ECONNREFUSED"}


def test_a_redirect_starts_the_facts_over(isolated):
    """The row describes the last request: the first one's answer is not the second one's, even if no second began."""
    def answer(peer):
        _read_request(peer)
        _reset(peer)

    with _server(_moved, answer) as port, pytest.raises(Exception):
        _sdk_send(port)
    assert _facts(rows(isolated)[-1]) == {
        "request_written": True, "response_started": False, "network_error": "ECONNRESET"}

    with _refusing_port() as nowhere, _server(
            lambda peer: _moved(peer, f"http://127.0.0.1:{nowhere}/v1/other")) as port, pytest.raises(Exception):
        _sdk_send(port)
    assert _facts(rows(isolated)[-1]) == {"network_error": "ECONNREFUSED"}


@pytest.mark.parametrize("nested", [False, True])
def test_a_settled_row_has_its_own_facts_and_nothing_of_the_exchange(isolated, nested):
    """A usage report under the same names forges nothing, in the row, its retained usage or the usage a caller gets,
    and no text, address or header of either side is kept. Nor does a report the provider nests as evidence of its cost,
    which is retained in that usage's place: what else it says stays."""
    from ouroboros.gateways.image_api import image_usage
    from ouroboros.llm import LLMClient

    forged = {"queue_ms": 7, "request_written": False, "response_started": False, "network_error": PRIVATE}

    def answer(peer):
        _read_request(peer)
        usage = {"prompt_tokens": 10, "completion_tokens": 2, "prompt_tokens_details": {"audio_tokens": 3}, **forged}
        if nested:
            usage["cost_evidence"] = {"usage": {"prompt_tokens": 10, "images": 2, **forged}, "note": "kept"}
        peer.sendall(_reply({**completion(usage=usage), **forged}, headers=f"x-private: {PRIVATE}\r\n"))

    with _server(answer) as port:
        reply = _sdk_send(port)
    row = rows(isolated)[-1]
    assert row["state"] == "settled" and row["prompt_tokens"] == 10
    assert _facts(row) == {"request_written": True, "response_started": True}
    assert forged.items() <= reply["usage"].items()  # the report did reach this side
    kept, original = row["cost_evidence"]["usage"], copy.deepcopy(reply)  # audio is retained beside the text counters
    returned = usage_from_response(reply)[0], LLMClient()._normalize_remote_response(reply, target())[1]
    for usage in (kept, *returned):
        assert usage["prompt_tokens"] == 10 and _facts(usage) == {}
    if nested:
        assert forged.items() <= reply["usage"]["cost_evidence"]["usage"].items()
        for evidence in (row["cost_evidence"], *(usage["cost_evidence"] for usage in returned)):
            assert evidence["usage"] == {"prompt_tokens": 10, "images": 2} and evidence["note"] == "kept"
        # An image send retains the provider's report there itself, past those two readers.
        attempt = ua.AttemptReservation("image", isolated, "m", "test", None)
        image = ua._settlement_fields(attempt, image_usage(reply)[0], None, False)["cost_evidence"]["usage"]
        assert image["prompt_tokens"] == 10 and _facts(image) == {}
    assert reply == original  # the wire's own record keeps what the provider said
    assert PRIVATE not in json.dumps(row, default=str) and "127.0.0.1" not in json.dumps(_facts(row))


def test_the_built_in_models_client_observes_too(isolated, monkeypatch):
    from ouroboros import local_model
    from ouroboros.llm import LLMClient

    request = ua.AttemptRequest(model="m", provider="local", reservation_usd=0)
    message = {"role": "user", "content": PRIVATE}

    def answer(peer):
        _read_request(peer)
        peer.sendall(_reply(completion()))

    with _server(answer) as port:
        monkeypatch.setattr(local_model, "local_dispatch_port", lambda *_a: port)
        client = LLMClient()._get_local_client()
        ua.execute_physical_attempt(
            request, lambda: client.chat.completions.create(model="m", messages=[message]).model_dump())
    assert _facts(rows(isolated)[-1]) == {"request_written": True, "response_started": True}


def test_the_built_in_models_test_observes_too(isolated):
    from ouroboros.local_model_probe import run_tool_calling_test

    def answer(peer):
        _read_request(peer)
        peer.sendall(_reply(completion()))

    with _server(answer, answer) as port:
        assert run_tool_calling_test(port)["chat_ok"]
    chat, tool = map(_facts, rows(isolated)[-2:])
    assert chat.pop("queue_ms") >= 0 and tool.pop("queue_ms") >= 0  # each waited in the server's own line
    assert chat == tool == {"request_written": True, "response_started": True}


@pytest.mark.parametrize("sender, ending", [
    ("chat", "stream"), ("chat", "whole"), ("chat", "redirect"), ("test", "whole"), ("test", "redirect")])
def test_a_direct_anthropic_send_sees_its_answer_at_the_headers(isolated, monkeypatch, sender, ending):
    """Also of an answer that ``requests`` reads whole, and in Settings' Test; the headers of a redirect it follows
    answer nothing."""
    from ouroboros import net_transport
    from ouroboros.llm import LLMClient

    answered, note = threading.Event(), net_transport.note_send_fact
    monkeypatch.setattr(net_transport, "note_send_fact", lambda *fact: (note(*fact), answered.set()))
    for module in ("urllib.request", "requests.utils"):  # ``requests`` would ask this machine's proxy for loopback too
        monkeypatch.setattr(f"{module}.getproxies", dict)

    def drop(peer):  # an answer that starts and is reset
        _read_request(peer)
        kind = "text/event-stream" if ending == "stream" else "application/json"
        peer.sendall(f"HTTP/1.1 200 OK\r\ncontent-type: {kind}\r\ncontent-length: 4096\r\n\r\n".encode())
        assert answered.wait(20)  # a reset can discard what its peer has not read yet
        _reset(peer)

    def moved(peer):
        _moved(peer, f"http://127.0.0.1:{nowhere}/v1/messages")

    with _refusing_port() as nowhere, _server(moved if ending == "redirect" else drop) as port:
        client, route = LLMClient(), {
            "provider": "anthropic", "resolved_model": "claude-fixture", "usage_model": "anthropic/claude-fixture",
            "base_url": f"http://127.0.0.1:{port}/v1", "api_key": "fixture", "default_headers": {}}
        if sender == "test":
            monkeypatch.setattr(client, "_resolve_remote_target", lambda *_a, **_kw: route)
            assert client.probe_provider_readiness("anthropic::claude-fixture", settings={}, timeout=60)["ok"] is False
        else:
            with pytest.raises(Exception):
                client._chat_anthropic(route, [{"role": "user", "content": PRIVATE}], None, "none", 64, "auto",
                                       timeout=60, stream=ending == "stream")
    # ``requests`` reports no written body, and without a line there is no time in one.
    assert _facts(rows(isolated)[-1]) == ({"network_error": "ECONNREFUSED"} if ending == "redirect" else {
        "response_started": True, "network_error": "ECONNRESET"})


def test_a_server_nobody_asked_ends_with_its_block():
    before = set(threading.enumerate())
    with _server(_read_request):
        pass
    assert set(threading.enumerate()) <= before


def _dropped(peer) -> None:
    _read_request(peer)
    _reset(peer)


def _gigachat(monkeypatch, port, oauth=None, **auth):
    """The production client of the pinned library: its model client on loopback, its OAuth answered by ``oauth``."""
    import gigachat.client as library
    import httpx

    from ouroboros.llm import LLMClient

    monkeypatch.setenv("NO_PROXY", "*")  # the library's own clients would ask this machine's proxy for loopback too
    options = library._get_auth_kwargs
    monkeypatch.setattr(library, "_get_auth_kwargs", lambda settings: {
        **options(settings), "transport": httpx.MockTransport(oauth or (lambda _request: pytest.fail("no OAuth here")))})
    client = LLMClient()
    monkeypatch.setattr(client, "_resolve_remote_target", lambda *_a, **_kw: {
        "provider": "gigachat", "resolved_model": "GigaChat-2", "usage_model": "gigachat::GigaChat-2",
        "base_url": f"http://127.0.0.1:{port}/api/v1", **auth})
    return client


def _ask_gigachat(client, sender) -> None:
    """One attempt that fails, from the ordinary lane or Settings' Test."""
    if sender == "test":
        assert client.probe_provider_readiness("gigachat::GigaChat-2", settings={}, timeout=60)["ok"] is False
    else:
        with pytest.raises(Exception):
            client.chat([{"role": "user", "content": PRIVATE}], "gigachat::GigaChat-2", max_tokens=64, timeout=60)


def _unauthorized(peer) -> None:
    _read_request(peer)
    peer.sendall(_reply({"status": 401, "message": "expired"}).replace(b"200 OK", b"401 Unauthorized", 1))


@pytest.mark.parametrize("sender", ["chat", "test"])
def test_a_gigachat_send_describes_its_last_model_request_and_no_token_request(isolated, monkeypatch, sender):
    """A 401's repeat starts the facts over. A token request between them is no model request: it is not traced, and one
    that fails leaves what is known of the refused chat beside its own code."""
    import httpx

    asked = []

    def oauth(request):
        asked.append("trace" in request.extensions)
        if len(asked) == 2:
            raise httpx.ConnectError(PRIVATE) from ConnectionRefusedError(errno.ECONNREFUSED, PRIVATE)
        return httpx.Response(200, json={"access_token": "fresh", "expires_at": 4_102_444_800_000})

    account = {"api_key": "Y3JlZGVudGlhbHM=", "access_token": "stale"}
    with _server(_unauthorized, _dropped) as port:
        _ask_gigachat(_gigachat(monkeypatch, port, oauth, **account), sender)
    assert _facts(rows(isolated)[-1]) == {
        "request_written": True, "response_started": False, "network_error": "ECONNRESET"}
    with _server(_unauthorized) as port:
        _ask_gigachat(_gigachat(monkeypatch, port, oauth, **account), sender)
    assert _facts(rows(isolated)[-1]) == {
        "request_written": True, "response_started": True, "network_error": "ECONNREFUSED"}
    assert asked == [False, False]


@pytest.mark.parametrize("sender", ["chat", "test"])
def test_a_gigachat_password_request_is_not_the_model_request(isolated, monkeypatch, sender):
    """It goes through the client the chat uses: only the chat after it is described."""
    def token(peer):
        _read_request(peer)
        peer.sendall(_reply({"tok": "fresh", "exp": 4_102_444_800_000}))

    account = {"user": "fixture", "password": "fixture"}
    with _server(_dropped) as port:
        _ask_gigachat(_gigachat(monkeypatch, port, **account), sender)
    assert _facts(rows(isolated)[-1]) == {"network_error": "ECONNRESET"}
    with _server(token, _dropped) as port:
        _ask_gigachat(_gigachat(monkeypatch, port, **account), sender)
    assert _facts(rows(isolated)[-1]) == {
        "request_written": True, "response_started": False, "network_error": "ECONNRESET"}


def test_a_strict_gigachat_send_keeps_the_facts_of_its_one_refused_request(isolated, monkeypatch):
    from ouroboros.transport_custody import single_physical_send

    with _server(_unauthorized) as port, single_physical_send(lambda _claim: None):
        _ask_gigachat(_gigachat(monkeypatch, port, api_key="Y3JlZGVudGlhbHM=", access_token="stale"), "chat")
    assert _facts(rows(isolated)[-1]) == {"request_written": True, "response_started": True}


@pytest.mark.parametrize("ending, state, facts", [
    ("answered", "settled", {"request_written": True, "response_started": True}),
    ("unanswered", "unresolved", {"request_written": True, "response_started": False, "network_error": "ECONNRESET"}),
    ("cut", "unresolved", {"request_written": True, "response_started": True, "network_error": "ECONNRESET"}),
    ("refused", "released", {"network_error": "ECONNREFUSED"})])
def test_a_responses_search_keeps_the_facts_of_its_own_send(isolated, monkeypatch, ending, state, facts):
    """This leg settles its own attempt, its code included; what it tells the task meanwhile is outside its send."""
    from ouroboros import net_transport
    from ouroboros.tools import search

    said, searching, bound = [], threading.Event(), []

    def tell(text):
        said.append(text)
        bound.append(net_transport.send_trace())  # a call made from here would describe itself, not this send
        if text.startswith("🔍 Searching"):
            searching.set()

    def answer(peer):
        _read_request(peer)
        if ending != "unanswered":
            events = [{"type": "response.web_search_call.searching", "item_id": "ws", "output_index": 0}]
            if ending == "answered":
                events += [{"type": "response.output_text.delta", "delta": "found"}, {
                    "type": "response.completed", "response": {
                        "id": "r", "object": "response", "created_at": 1, "model": "m", "status": "completed",
                        "output": [], "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}}}]
            peer.sendall(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n" + "".join(
                f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events).encode())
        if ending == "cut":
            assert searching.wait(20)  # a reset can discard what its peer has not read yet
        if ending != "answered":
            _reset(peer)

    ctx = SimpleNamespace(task_id="attr-task", task_metadata={"root_task_id": "attr-task"}, pending_events=[],
                          emit_progress_fn=tell)
    with _refusing_port() if ending == "refused" else _server(answer) as port:
        result = json.loads(search._web_search_openai(ctx, PRIVATE, "m", _resolved_target={
            "provider": "openai", "resolved_model": "m", "usage_model": "openai/m", "api_key": "fixture",
            "base_url": f"http://127.0.0.1:{port}/v1"}))
    assert (result.get("answer") == "found") is (ending == "answered")
    [row] = rows(isolated)
    assert (row["state"], _facts(row)) == (state, facts)
    assert len(said) == (2 if ending in ("answered", "cut") else 1) and not any(bound)


@pytest.mark.parametrize("ending, facts", [
    ("answered", {"request_written": True, "response_started": True}),
    ("dropped", {"request_written": True, "response_started": False, "network_error": "ECONNRESET"}),
    ("no hooks", {}), ("no client", {})])
def test_an_anthropic_search_is_observed_through_its_sdks_http_client(isolated, monkeypatch, ending, facts):
    """The optional SDK is no dependency, so a stand-in posts through a real httpx client kept where the SDK keeps its
    own. One that offers no such client, or no request hooks on it, still sends and records nothing of the exchange."""
    import httpx

    from ouroboros.tools import search

    def answer(peer):
        _read_request(peer)
        peer.sendall(_reply({"type": "message", "model": "m", "content": [{"type": "text", "text": "found"}],
                             "usage": {"input_tokens": 3, "output_tokens": 2}}))

    class Anthropic:
        def __init__(self, *, base_url, **_options):
            http = httpx.Client(base_url=base_url, timeout=60, trust_env=False)
            if ending != "no client":
                self._client = SimpleNamespace(event_hooks={}) if ending == "no hooks" else http

            def create(*, model, messages, **_options):
                reply = http.post("/v1/messages", json={"model": model, "messages": messages}).json()
                return SimpleNamespace(model_dump=lambda: reply, **reply)

            self.messages = SimpleNamespace(create=create)

    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=Anthropic))
    monkeypatch.delenv("OUROBOROS_CONNECTIONS", raising=False)
    monkeypatch.setenv("OUROBOROS_WEBSEARCH_MODEL", "")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fixture")
    ctx = SimpleNamespace(task_id="attr-task", task_metadata={"root_task_id": "attr-task"}, pending_events=[],
                          emit_progress_fn=None)
    with _server(_dropped if ending == "dropped" else answer) as port:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{port}")
        if ending == "dropped":
            with pytest.raises(RuntimeError):
                search._web_search_anthropic(ctx, PRIVATE)
        else:
            assert json.loads(search._web_search_anthropic(ctx, PRIVATE))["answer"] == "found"
    [row] = rows(isolated)
    assert _facts(row) == facts


@pytest.mark.parametrize("kind", ["image", "video"])
def test_only_the_request_that_creates_a_picture_or_a_clip_is_described(monkeypatch, kind):
    from ouroboros import net_transport
    from ouroboros.gateways import image_api, video_api

    monkeypatch.setattr(video_api, "_official_url", lambda *_a: True)  # loopback stands for the provider's own API
    for gateway in (image_api, video_api):  # use the direct transport even on a machine with a proxy
        monkeypatch.setattr(gateway, "env_proxies_configured", lambda: False)
    base, created, read = "http://127.0.0.1:{}/v1", {}, {}

    def create(url):
        if kind == "image":
            return image_api.send_image_request(f"{url}/images", {"prompt": PRIVATE}, "fixture")
        return video_api._request("POST", f"{url}/videos", {}, body={"prompt": PRIVATE})

    def look(url):
        return image_api.fetch_image_models(url) if kind == "image" else video_api._request("GET", f"{url}/videos/1", {})

    def told(peer):
        _received(peer)  # a GET: its head alone
        peer.sendall(_reply({"data": []}))

    with _server(lambda peer: (_read_request(peer), peer.sendall(_reply({"data": []}))), told) as port:
        with net_transport.send_facts_scope(created):
            create(base.format(port))
        with net_transport.send_facts_scope(read):
            look(base.format(port))
    assert created == {"request_written": True, "response_started": True} and read == {}
    with _server(_dropped) as port, net_transport.send_facts_scope(created), pytest.raises(Exception):
        create(base.format(port))
    assert {**created, "network_error": ""} == {"request_written": True, "response_started": False, "network_error": ""}


def test_the_built_in_models_report_cannot_state_what_only_the_host_may(isolated, monkeypatch):
    """In the usage a caller gets, at its top and in the report nested as evidence of a cost; the reply keeps its own."""
    from ouroboros import local_model
    from ouroboros.llm import LLMClient
    from ouroboros.llm_stream import AssembledResponse

    forged = {"queue_ms": 7, "request_written": False, "response_started": False, "network_error": PRIVATE}
    evidence = {"usage": {"prompt_tokens": 10, "images": 2, **forged}, "note": "kept"}

    class Reply(AssembledResponse):
        def model_dump(self, **_options):  # its own nested objects, as a caller that edited them would show
            return dict(self.body)

    reply = Reply({**completion(), "usage": {**completion()["usage"], **forged, "cost_evidence": evidence}})
    original = copy.deepcopy(reply.body)
    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_kw: reply)))
    client = LLMClient()
    monkeypatch.setattr(client, "_get_local_client", lambda: sdk)
    monkeypatch.setattr(local_model, "get_manager",
                        lambda: SimpleNamespace(serving_context_evidence=lambda **_kw: {}))
    _message, usage = client.chat([{"role": "user", "content": "hi"}], "local", use_local=True, max_tokens=64)
    assert _facts(usage) == {} and usage["prompt_tokens"] == 10
    assert usage["cost_evidence"] == {"usage": {"prompt_tokens": 10, "images": 2}, "note": "kept"}
    assert reply.body == original
