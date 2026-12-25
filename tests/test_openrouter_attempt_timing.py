"""A send's host-measured time reaches the ledger bound to its own attempt, never through returned usage (#4951).

A controlled clock runs the stamping modules 750 ms past the dispatch start, so every carried time is known to be
the host's own, nonzero measurement: through sync and async JSON sends, sync and async streams, a refused send
(the Chat driver's and a direct Anthropic one's) and a late receipt, and on to ``inspect_route``. A provider's field
of the same name is never read as timing.
"""

from __future__ import annotations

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


@pytest.mark.parametrize("asynchronous", [False, True])
def test_json_send_time_is_settled_from_its_attempt_never_from_returned_usage(isolated, slow_clock, asynchronous):
    spoofed = completion(usage={"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.25,
                                "duration_ms": 1, "ttft_ms": 1})
    result = run_driver(lambda **_k: spoofed, payload(), target(), asynchronous=asynchronous)
    row = rows(isolated)[-1]
    assert row["state"] == "settled" and _measured(row) and "ttft_ms" not in row  # a JSON send has no first token
    usage, _cost, _final = usage_from_response(result, provider="openrouter")
    assert "duration_ms" not in usage and "ttft_ms" not in usage  # returned usage carries no timing


@pytest.mark.parametrize("asynchronous", [False, True])
def test_stream_time_and_first_token_are_its_own_assembly_receipt(isolated, slow_clock, asynchronous):
    wire = sse(chunk({"role": "assistant", "content": "do"}), chunk({"content": "ne"}, "stop"),
               chunk({}, "stop", usage={**completion()["usage"], "duration_ms": 1, "ttft_ms": 1}))
    result = run_driver(lambda **_k: SimpleNamespace(response=WireResponse(wire)), payload(stream=True), target(),
                        asynchronous=asynchronous)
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
