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
    """A loopback server: each connection in turn goes to the next of ``answers`` and is closed after it."""
    with socket.create_server(("127.0.0.1", 0)) as listener:
        def serve():
            for answer in answers:
                try:
                    peer, _ = listener.accept()
                except OSError:
                    return
                with peer, contextlib.suppress(OSError):
                    peer.settimeout(20)
                    answer(peer)

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        yield listener.getsockname()[1]
    thread.join(20)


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
