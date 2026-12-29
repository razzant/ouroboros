"""Received price and generation identity belong to the exact physical send."""
from __future__ import annotations

import asyncio
import hashlib
import json
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import usage_accounting as ua
from ouroboros.llm import LLMClient
from ouroboros.llm_stream import AssembledResponse, IncompleteProviderStream, consume_stream
from tests._usage_store_testing import ledger_rows


def target(provider="openrouter"):
    return {"provider": provider, "resolved_model": "vendor/fixture", "usage_model": "vendor/fixture",
            "base_url": "https://provider.invalid/v1", "api_key": "fixture-key",
            "supports_openrouter_extensions": provider == "openrouter", "supports_generation_cost": True}


def frame(*, generation="gen-fixture", usage=None, finish=None):
    body = {"id": generation, "choices": [{"index": 0, "delta": {"content": "answer"},
                                           "finish_reason": finish}]}
    if usage is not None:
        body["usage"] = usage
    return ("data: " + json.dumps(body) + "\n\n").encode()


class Wire:
    status_code = 200  # The native Messages sender also uses this fixture.

    def __init__(self, chunks, *, read_error=None, close_error=None, header="", step=None):
        self.chunks, self.read_error, self.close_error = chunks, read_error, close_error
        self.headers = {"x-generation-id": header} if header else {}
        self.step = step
        self.close_calls = 0

    def iter_bytes(self):
        for index, chunk in enumerate(self.chunks):
            if self.step:
                self.step(index)
            yield chunk
        if self.read_error is not None:
            raise self.read_error

    def iter_content(self, **_kwargs):
        return self.iter_bytes()

    def close(self):
        self.close_calls += 1
        if self.close_error is not None:
            raise self.close_error


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    import ouroboros.pricing as pricing
    import ouroboros.request_wire_contract as wire

    monkeypatch.setattr(wire, "canonical_wire_evidence_root", lambda: tmp_path)
    monkeypatch.setattr(pricing, "estimate_cost_optional", lambda *a, **k: None)
    monkeypatch.setattr(ua, "_reservation_cost", lambda request: 2.0)
    monkeypatch.setattr(LLMClient, "_get_supported_parameters", lambda *a, **k: None)
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    with ua.usage_scope(ua.UsageScope(drive_root=tmp_path, task_id="money-task", root_task_id="money-task")):
        yield tmp_path


def run_driver(wire, *, provider="openrouter"):
    client = LLMClient()
    kwargs = {"model": "vendor/fixture", "messages": [{"role": "user", "content": "hello"}],
              "max_tokens": 100, "stream": True}
    return client._create_chat_completion_with_retries(lambda **kw: wire, kwargs, target(provider))


@pytest.mark.parametrize("phase", ["read", "close", "cancel"])
@pytest.mark.parametrize("cost", [0.0, 1.25])
@pytest.mark.parametrize("envelope", [False, True], ids=["usage", "envelope"])
def test_received_price_survives_stream_failure(isolated, phase, cost, envelope):
    failure = asyncio.CancelledError("owner stop") if phase == "cancel" else RuntimeError("wire failed")
    usage = {"prompt_tokens": 11, "completion_tokens": 3}
    if not envelope:
        usage["cost"] = cost
    chunks = [frame(usage=usage, finish="stop")]
    if envelope:
        chunks.append(("data: " + json.dumps({"total_cost_usd": cost}) + "\n\n").encode())
    if phase == "close":
        chunks.append(b"data: [DONE]\n\n")
    wire = Wire(chunks, read_error=failure if phase != "close" else None,
                close_error=failure if phase == "close" else RuntimeError("cleanup failed too"))
    with pytest.raises(type(failure)) as caught:
        run_driver(wire)
    assert caught.value is failure
    # The physical failure retains its usage and no caller receives a partial reply.
    assert failure.stream_usage["total_cost_usd" if envelope else "cost"] == cost
    rows = ledger_rows(isolated)
    assert len(rows) == 1  # No repeated generation after partial response or Stop.
    assert rows[0]["cost_usd"] == cost and rows[0]["cost_final"] is True
    assert rows[0]["prompt_tokens"] == 11 and rows[0]["completion_tokens"] == 3
    assert rows[0]["provider_receipt_binding"]["generation_id"] == "gen-fixture"
    assert wire.close_calls >= 1


_EMPTY_STOP = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
_FINISH_COUNTS = {"prompt_tokens": 19, "completion_tokens": 4}
_SPLIT_REASONING = {**_FINISH_COUNTS, "completion_tokens_details": {"reasoning_tokens": 2}}


@pytest.mark.parametrize("first,last,expected", [
    pytest.param({"usage": {"cost_usd": 0, "prompt_tokens": 0}}, {"usage": {"prompt_tokens": 19}},
                 None, id="input-only-after-zero"),
    pytest.param({"usage": {"cost_usd": 0.02}}, {"usage": {"prompt_tokens": 19}}, 0.02, id="paid-before-cut"),
    pytest.param({"usage": {"cost": 0, "completion_tokens": 5}}, {"usage": {"completion_tokens": 5, "cost_usd": 0}},
                 0, id="counted-zero-repeated-before-finish"),
    pytest.param({"usage": {"cost": 0, "completion_tokens": 5}}, {"usage": {"completion_tokens": 6, "cost_usd": 0}},
                 None, id="alias-after-more-work"),
    pytest.param({"usage": {"cost": 0, "completion_tokens": 5}},
                 {**_EMPTY_STOP, "usage": {"completion_tokens": 5}}, 0, id="counted-zero-before-empty-finish"),
    pytest.param({"usage": {"cost": 0, "completion_tokens": 5}},
                 {**_EMPTY_STOP, "usage": {"completion_tokens": 5, "cost_usd": 0}},
                 0, id="counted-zero-repeated-at-finish"),
    pytest.param({"usage": {**_FINISH_COUNTS, "cost": 0}},
                 {**_EMPTY_STOP, "usage": {**_SPLIT_REASONING, "cost_usd": 0}}, 0, id="first-reasoning-split-repeats-zero"),
    pytest.param({**_EMPTY_STOP, "usage": {**_FINISH_COUNTS, "cost": 0}},
                 {"usage": {**_SPLIT_REASONING, "cost_usd": .02}}, None, id="first-reasoning-split-conflicts"),
    pytest.param({"usage": {"cost": 0, "completion_tokens": 5}},
                 {**_EMPTY_STOP, "usage": {"completion_tokens": 6, "cost_usd": 0}},
                 None, id="more-work-at-finish"),
    pytest.param({"choices": [{"index": 0, "delta": {"content": "answer"}}], "usage": {"cost": 0}},
                 {**_EMPTY_STOP, "usage": {"cost_usd": 0}}, None, id="counterless-zero-repeated-at-finish"),
    pytest.param({"is_byok": True}, {"usage": {"completion_tokens": 5, "cost_usd": .02}},
                 None, id="outer-wallet-before-cut"),
    pytest.param(None, {"usage": {"completion_tokens": 4, "cost_usd": 0}}, None, id="alias-alone-at-close"),
    pytest.param(None, {"usage": {"completion_tokens": 4, "cost": 0, "cost_usd": 0}}, 0, id="standard-zero-at-close"),
])
def test_gateway_price_on_interrupted_chat(isolated, first, last, expected):
    failure = httpx.ReadError("interrupted")
    if first is None:
        wire = Wire([frame(usage=last["usage"], finish="stop"), b"data: [DONE]\n\n"], close_error=failure)
    else:
        wire = native_wire([first, last], read_error=failure)
    with pytest.raises(httpx.ReadError):
        run_driver(wire, provider="openai-compatible")
    row, = ledger_rows(isolated)
    assert (row["state"], row.get("cost_usd"), bool(row.get("cost_final"))) == (
        "settled" if expected is not None else "unresolved", expected, expected is not None)
    if first is not None and expected:
        assert failure.stream_usage == {**first["usage"], **last["usage"]}


@pytest.mark.parametrize("routed,total,expected", [(True, None, None), (False, None, 0.0), (True, 0, 0.0)])
def test_chat_error_zero_remembers_routing_before_output(isolated, routed, total, expected):
    from ouroboros.llm_stream import ProviderStreamError

    head = {"choices": [{"index": 0, "delta": {"role": "assistant"}}]}
    if routed:
        head["provider"] = "OpenAI"
    failure = {"error": {"code": 400}, "usage": {"cost_usd": 0}}
    if total is not None:
        failure["total_cost_usd"] = total
    with pytest.raises(ProviderStreamError):
        run_driver(native_wire([head, failure]))
    row, = ledger_rows(isolated)
    assert (row["state"], row.get("cost_usd"), bool(row.get("cost_final"))) == (
        "settled" if expected is not None else "unresolved", expected, expected is not None)


_RESPONSE_COUNTS = {"input_tokens": 10, "output_tokens": 2}


@pytest.mark.parametrize("prior,terminal,close_error,expected", [
    pytest.param(None, {"usage": {**_RESPONSE_COUNTS, "cost_usd": 0}}, False, None, id="failed-with-counts"),
    pytest.param(None, {"usage": {**_RESPONSE_COUNTS, "cost_usd": 0}}, True, None, id="close-with-counts"),
    pytest.param(None, {"usage": {"cost_usd": 0}, "error": {"usage": {"output_tokens": 2}}},
                 True, None, id="close-with-nested-counts"),
    pytest.param({"usage": {"cost_usd": 0}}, {"usage": _RESPONSE_COUNTS}, True, None, id="close-after-counter-only-terminal"),
    pytest.param({"usage": {**_RESPONSE_COUNTS, "cost": 0}}, {"usage": {**_RESPONSE_COUNTS, "cost_usd": 0}},
                 True, None, id="queued-zero-repeated-at-close"),
    pytest.param({"usage": {**_RESPONSE_COUNTS, "cost": 0}, "error": {"usage": {"output_tokens": 2, "cost": 0}}},
                 {"usage": {**_RESPONSE_COUNTS, "cost_usd": 0}}, True, None, id="queued-error-zero-repeated-at-close"),
    pytest.param({"usage": {"cost_usd": .02}}, {"usage": {**_RESPONSE_COUNTS, "cost": .03, "total_cost": .04}},
                 False, .03, id="queued-alias"),
    pytest.param({"usage": {"cost": 0}}, {"usage": {**_RESPONSE_COUNTS, "cost_usd": .02}}, False, .02, id="queued-zero"),
])
def test_gateway_price_on_responses_stream(isolated, prior, terminal, close_error, expected):
    # No deltas. Only the terminal counters show that the provider worked.
    status = "failed" if prior is None else "completed"
    body = {"object": "response", "status": status, "output": [], **terminal}
    events = [{"type": "response.queued", "response": {"status": "queued", **(prior or {"usage": None})}},
              {"type": f"response.{status}", "response": body}]
    wire = native_wire(events, close_error=httpx.ReadError("close") if close_error else None)
    request = ua.AttemptRequest(model="fixture", provider="openai", reservation_usd=2, drive_root=isolated,
                                provider_reported_cost_only=True)
    if close_error:
        with pytest.raises(httpx.ReadError):
            ua.execute_physical_attempt(request, lambda: consume_stream(wire, responses=True))
    else:
        reply = ua.execute_physical_attempt(request, lambda: consume_stream(wire, responses=True))
        assert ua.usage_from_response(reply, provider="openai")[1:] == (expected, expected is not None)
    row, = ledger_rows(isolated)
    assert (row["state"], row.get("cost_usd"), bool(row.get("cost_final"))) == (
        "settled" if expected is not None else "unresolved", expected, expected is not None)


@pytest.mark.parametrize("ending,upstream,state,amount", [
    pytest.param("socket", None, "unresolved", None, id="fee-alone-socket-loss"),
    pytest.param("eof", None, "unresolved", None, id="fee-alone-eof"),
    pytest.param("socket", 0.02, "settled", 0.03, id="whole-byok-amount-socket-loss"),
    pytest.param("close-after-terminal", None, "settled", None, id="fee-alone-after-terminal"),
])
def test_a_byok_gateway_fee_alone_cannot_settle_a_lost_stream(isolated, ending, upstream, state, amount):
    """Before terminal framing only the whole sourced amount (here the gateway fee plus the provider-billed share)
    settles a lost socket or an EOF; the fee alone leaves the original attempt unresolved, sent once."""
    usage = {"prompt_tokens": 11, "completion_tokens": 3, "cost": 0.01, "is_byok": True}
    if upstream is not None:
        usage["cost_details"] = {"upstream_inference_cost": upstream}
    terminal = ending == "close-after-terminal"
    chunks = [frame(usage=usage, finish="stop" if terminal else None)] + ([b"data: [DONE]\n\n"] if terminal else [])
    failure = RuntimeError("socket lost")
    wire = Wire(chunks, read_error=failure if ending == "socket" else None, close_error=failure if terminal else None)
    with pytest.raises(RuntimeError) as caught:
        run_driver(wire)
    assert isinstance(caught.value, IncompleteProviderStream) if ending == "eof" else caught.value is failure
    row, = ledger_rows(isolated)  # one physical send: the lost stream is never replayed
    assert row["state"] == state
    assert row.get("cost_usd") == (None if amount is None else pytest.approx(amount, abs=1e-12))
    assert bool(row.get("cost_final")) is (amount is not None)
    assert (getattr(caught.value, "stream_usage", None) is None) is (state == "unresolved")


@pytest.mark.parametrize("ending, delta, completion, final", [
    pytest.param("eof", {"content": "partial"}, 0, False, id="partial-eof"),
    pytest.param("socket", {"content": "partial"}, 0, False, id="partial-read-error"),
    pytest.param("eof", {"role": "assistant"}, 0, True, id="role-only-control"),
    pytest.param("socket", {"content": "partial"}, 5, True, id="billed-free-control"),
    pytest.param("finished", {"content": "answer"}, 0, True, id="finished-control"),
])
def test_provisional_chat_zero_needs_to_agree_with_the_received_stream(isolated, ending, delta, completion, final):
    choice = {"index": 0, "delta": delta, "finish_reason": "stop" if ending == "finished" else None}
    frames = [{"choices": [choice]}, {"usage": {"prompt_tokens": 100, "completion_tokens": completion, "cost": 0}}]
    wire = Wire([f"data: {json.dumps(chunk)}\n\n".encode() for chunk in frames],
                read_error=httpx.ReadError("synthetic disconnection") if ending == "socket" else None)
    if ending == "finished":
        run_driver(wire)
    else:
        with pytest.raises(httpx.ReadError if ending == "socket" else IncompleteProviderStream) as failed:
            run_driver(wire)
        assert failed.value.stream_receipt["refusal_prior_work"] is ("content" in delta)
    row, = ledger_rows(isolated)
    assert (row["state"], row.get("cost_usd"), bool(row.get("cost_final"))) == (
        "settled" if final else "unresolved", 0 if final else None, final)
    assert ua.usage_projection(isolated)["unresolved_upper_bound_usd"] == (0 if final else 2)


@pytest.mark.parametrize("ending, final_bill, expected", [
    pytest.param("done-only", None, None, id="done-without-finish"),
    pytest.param("close", None, None, id="close-without-final-price"),
    pytest.param("close", {"cost": 0}, 0, id="close-keeps-terminal-zero"),
    pytest.param("close", {"cost": 0, "total_cost": .03}, None, id="close-conflicting-terminal-amounts"),
])
def test_chat_terminal_fault_does_not_upgrade_the_starting_zero(isolated, ending, final_bill, expected):
    start = b'data: {"usage":{"prompt_tokens":100,"completion_tokens":0,"cost":0}}\n\n'
    chunks = [start, frame(finish="stop" if ending == "close" else None, usage=final_bill), b"data: [DONE]\n\n"]
    wire = Wire(chunks, close_error=httpx.ReadError("synthetic close failure") if ending == "close" else None)
    with pytest.raises(RuntimeError if ending == "done-only" else httpx.ReadError):
        run_driver(wire)
    row, = ledger_rows(isolated)
    assert (row["state"], row.get("cost_usd"), bool(row.get("cost_final"))) == (
        "unresolved" if expected is None else "settled", expected, expected is not None)


@pytest.mark.parametrize("ending,text,late_usage,late_total,expected", [
    pytest.param("eof", True, {"completion_tokens": 3}, None, None, id="eof-after-more-output"),
    pytest.param("read", False, {"completion_tokens": 3}, None, None, id="read-after-counter-growth"),
    pytest.param("done", True, {"completion_tokens": 1}, None, None, id="done-after-text-without-counter-growth"),
    pytest.param("done", True, {"completion_tokens": 3, "cost": 0}, None, 0, id="done-with-actual-zero"),
    pytest.param("done", True, {"completion_tokens": 3}, 0.25, 0.25, id="done-with-later-envelope-price"),
])
def test_chat_price_needs_a_source_after_later_output(isolated, monkeypatch, ending, text, late_usage, late_total, expected):
    monkeypatch.setattr("ouroboros.pricing.estimate_cost_optional",
                        lambda *a, **kw: pytest.fail("received price evidence must not trigger a fresh lookup"))

    def chunk(body):
        return ("data: " + json.dumps(body) + "\n\n").encode()

    chunks = [frame(usage={"prompt_tokens": 9, "completion_tokens": 1, "cost": 0}),
              chunk({"usage": late_usage, **({"total_cost_usd": late_total} if late_total is not None else {}),
                     "choices": [{"index": 0, "delta": {"content": " more"} if text else {},
                                  "finish_reason": "stop" if ending == "done" else None}]})]
    if ending == "done":
        response = run_driver(Wire([*chunks, b"data: [DONE]\n\n"]))
        body = response.model_dump()
        assert body["usage"]["cost"] == 0  # The assembled provider body is still evidence, not the bill.
        message, usage = LLMClient()._normalize_remote_response(body, target(), skip_cost_fetch=True,
                                                                wire_completion=response)
        assert message["content"] == "answer more"
        assert (usage["cost"], usage["cost_final"], bool(usage.get("cost_invalid"))) == (
            expected, expected is not None, expected is None)
    else:
        error = httpx.ReadError("synthetic read disconnected") if ending == "read" else None
        with pytest.raises(httpx.ReadError if error is not None else IncompleteProviderStream):
            run_driver(Wire(chunks, read_error=error))
    row, = ledger_rows(isolated)
    assert (row["state"], row.get("cost_usd"), bool(row.get("cost_final"))) == (
        "settled" if ending == "done" else "unresolved", expected, expected is not None)
    assert row["provider_token_receipt"] == {"prompt_tokens": 9, "completion_tokens": late_usage["completion_tokens"]}


@pytest.mark.parametrize("prior,final_bill,state,amount", [
    pytest.param([frame(finish="stop", usage={**_FINISH_COUNTS, "cost": 0})],
                 {"usage": {**_FINISH_COUNTS, "total_tokens": 23, "cost_usd": .02}},
                 "settled", 0, id="trailer-adds-total"),
    pytest.param([frame(finish="stop", usage={**_FINISH_COUNTS, "cost": 0})],
                 {"usage": {**_FINISH_COUNTS, "prompt_tokens_details": {"cached_tokens": 8}, "cost_usd": .02}},
                 "settled", 0, id="trailer-details-cache"),
    pytest.param([frame(finish="stop", usage={**_FINISH_COUNTS, "cost": 0})],
                 {"usage": {**_FINISH_COUNTS, "total_tokens": 23, "completion_tokens_details": {"reasoning_tokens": 2},
                            "cost_usd": .02}}, "settled", 0, id="trailer-details-reasoning"),
    pytest.param([frame(finish="stop", usage={**_FINISH_COUNTS, "cost": 0,
                                              "completion_tokens_details": {"reasoning_tokens": 0}})],
                 {"usage": {**_FINISH_COUNTS, "completion_tokens_details": {"reasoning_tokens": 2}, "cost_usd": .02}},
                 "settled", .02, id="reasoning-count-increases"),
    pytest.param([frame(finish="stop", usage={**_FINISH_COUNTS, "cost": 0})],
                 {"usage": {**_FINISH_COUNTS, "completion_tokens_details": {"reasoning_tokens": 5}, "cost_usd": .02}},
                 "settled", .02, id="reasoning-exceeds-counted-output"),
    pytest.param([frame(finish="stop", usage={**_FINISH_COUNTS, "cost": 0, "cached_tokens": 0})],
                 {"usage": {**_FINISH_COUNTS, "cached_tokens": 8, "cost_usd": .02}},
                 "settled", .02, id="cache-count-increases"),
    pytest.param([frame(finish="stop", usage={**_FINISH_COUNTS, "cost": 0})],
                 {"usage": {"total_tokens": 24, "cost_usd": .02}}, "settled", .02, id="total-increases"),
    pytest.param([frame(usage={"cost_details": {"upstream_inference_cost": .25}})],
                 {"usage": {"cost_usd": .02}}, "settled", .02, id="retail-upstream-on-another-frame"),
    pytest.param([frame()], {"usage": {"cost": "pending", "cost_usd": 0}},
                 "settled", None, id="unconfirmed-zero-beside-malformed-charge"),
    pytest.param([b'data: {"usage":{"cost":0,"completion_tokens":0}}\n\n', frame()],
                 {"usage": {"completion_tokens": 4, "cost_usd": .02}}, "settled", .02, id="alias-after-starting-zero"),
    pytest.param([frame(finish="stop", usage={"prompt_tokens": 0, "completion_tokens": 4, "cost": 0})],
                 {"usage": {"prompt_tokens": 19, "completion_tokens": 4, "cost_usd": .02}},
                 "settled", .02, id="alias-after-input-growth"),
    pytest.param([frame()], {"usage": {"cost": 0}, "metadata": {"usage": {"cost_usd": .04}}},
                 "settled", 0, id="successful-zero-before-metadata-alias"),
    pytest.param([frame(usage={"completion_tokens": 5, "cost": 0})], {"total_cost_usd": 0.25},
                 "settled", 0.25, id="later-envelope-price"),
    pytest.param([frame(usage={"completion_tokens": 5, "cost": 0.25})], {"usage": {"cost": 0}},
                 "unresolved", None, id="conflicting-usage-zero"),
    pytest.param([frame(usage={"completion_tokens": 5, "cost": 0.25})], {"total_cost_usd": 0},
                 "unresolved", None, id="conflicting-envelope-zero"),
    pytest.param([frame(), b'data: {"usage":{"completion_tokens":0,"cost":0}}\n\n'], {},
                 "settled", None, id="zero-count-before-finish"),
    pytest.param([b'data: {"metadata":{}}\n\n', frame(), b'data: {"usage":{"cost":0}}\n\n'], {},
                 "settled", None, id="missing-count-after-empty-metadata"),
    pytest.param([frame(usage={"completion_tokens": 5, "cost": 0})], {},
                 "settled", 0, id="counted-zero-before-finish"),
    pytest.param([frame(usage={"completion_tokens": 5, "cost": 0})],
                 {"usage": {"completion_tokens": 5, "cost": "invalid"}},
                 "settled", None, id="invalid-terminal-price-after-zero"),
    pytest.param([frame()], {"usage": {"completion_tokens": 5, "cost": 0, "total_cost": "invalid"}},
                 "settled", None, id="invalid-total-beside-zero"),
    pytest.param([frame()], {"usage": {"completion_tokens": 5, "cost": "invalid"}, "total_cost_usd": 0},
                 "settled", 0, id="explicit-zero-despite-invalid-alias"),
    pytest.param([frame(finish="stop", usage={"completion_tokens": 5, "cost": 0}),
                  b'data: {"usage":{"completion_tokens":6}}\n\n'], {},
                 "settled", None, id="terminal-zero-before-counter-growth"),
])
def test_completed_chat_zero_respects_work_and_billing_order(isolated, monkeypatch, prior, final_bill, state, amount):
    final = {**_EMPTY_STOP, **final_bill}
    wire = Wire([*prior, ("data: " + json.dumps(final) + "\n\n").encode(), b"data: [DONE]\n\n"])
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return wire

    client = LLMClient()
    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(client, "_resolve_remote_target", lambda model: target())
    monkeypatch.setattr(client, "_get_remote_client", lambda _route: sdk)
    monkeypatch.setattr("ouroboros.pricing.estimate_cost_optional",
                        lambda *a, **kw: pytest.fail("received price evidence must not trigger a fresh lookup"))
    message, usage = client.chat([{"role": "user", "content": "hello"}], "vendor/fixture", max_tokens=100, stream=True)

    assert message["content"] == "answer" and len(calls) == 1 and calls[0]["stream"] is True
    assert (usage["cost"], usage["cost_final"], bool(usage.get("cost_invalid"))) == (
        amount, amount is not None, amount is None)
    row, = ledger_rows(isolated)
    assert (row["state"], row.get("cost_usd"), bool(row.get("cost_final"))) == (state, amount, amount is not None)
    assert ua.usage_projection(isolated)["unresolved_upper_bound_usd"] == (2 if amount is None else 0)


@pytest.mark.parametrize("ending", ["done", "close-error", "read-error", "sse-error"])
@pytest.mark.parametrize("later,amount", [
    pytest.param(0.40, None, id="positive-prices-disagree"),
    pytest.param(0.20, 0.20, id="positive-prices-agree"),
])
def test_chat_reconciles_two_terminal_prices(isolated, ending, later, amount):
    from ouroboros.llm_stream import ProviderStreamError

    last_usage = {"completion_tokens": 5, "cost": later}
    chunks = [frame(finish="stop", usage={"prompt_tokens": 9, "completion_tokens": 5, "cost": 0.20}),
              f'data: {json.dumps({"usage": last_usage})}\n\n'.encode()]
    if ending == "done":
        response = run_driver(Wire([*chunks, b"data: [DONE]\n\n"]))
        message, usage = LLMClient()._normalize_remote_response(
            response.model_dump(), target(), skip_cost_fetch=True, wire_completion=response)
        assert message["content"] == "answer"
        assert (usage["cost"], usage["cost_final"], bool(usage.get("cost_invalid"))) == (
            amount, amount is not None, amount is None)
    elif ending == "close-error":
        with pytest.raises(RuntimeError, match="synthetic close failure") as failed:
            run_driver(Wire([*chunks, b"data: [DONE]\n\n"], close_error=RuntimeError("synthetic close failure")))
        assert failed.value.stream_receipt["complete"] is True
    elif ending == "sse-error":
        chunks.append(b'data: {"error":{"type":"api_error","message":"synthetic stream error"}}\n\n')
        with pytest.raises(ProviderStreamError) as failed:
            run_driver(Wire(chunks))
        assert [report["usage"]["cost"] for report in failed.value.stream_prior_usage] == [0.20, later]
        assert failed.value.stream_receipt["refusal_prior_work"] is True
    else:
        # EOF after finish_reason is a successful Chat close; a read error actually interrupts it.
        with pytest.raises(httpx.ReadError):
            run_driver(Wire(chunks, read_error=httpx.ReadError("synthetic disconnection")))
    row, = ledger_rows(isolated)
    assert (row["state"], row.get("cost_usd"), bool(row.get("cost_final"))) == (
        "unresolved" if amount is None else "settled", amount, amount is not None)
    assert row["provider_token_receipt"] == {"prompt_tokens": 9, "completion_tokens": 5}
    assert ua.usage_projection(isolated)["unresolved_upper_bound_usd"] == (2 if amount is None else 0)


@pytest.mark.parametrize("header", ["", "gen-fixture"])
def test_generation_is_bound_before_stream_finishes_once(isolated, monkeypatch, header):
    observations = []
    bind = ua.bind_provider_generation

    def observe(generation_id, **kwargs):
        observations.append(generation_id)
        return bind(generation_id, **kwargs)

    monkeypatch.setattr(ua, "bind_provider_generation", observe)

    def step(index):
        if index or header:
            row = ledger_rows(isolated)[0]
            assert row["state"] == "dispatched"
            binding = row["provider_receipt_binding"]
            assert binding["generation_id"] == "gen-fixture"
            assert binding["endpoint"] == "https://provider.invalid/v1/"  # SDK base used to append a resource
            assert binding["credential_sha256"] == hashlib.sha256(b"fixture-key").hexdigest()
            assert "fixture-key" not in json.dumps(row)

    wire = Wire([frame(), frame(usage={"cost": 0.2}, finish="stop"), b"data: [DONE]\n\n"],
                header=header, step=step)
    assert run_driver(wire).model_dump()["choices"][0]["message"]["content"]
    # Header/chunk repetitions and post-response accounting do not open another
    # generation-binding transaction once the first observation was retained.
    assert observations == ["gen-fixture"]


@pytest.mark.parametrize("header", ["gen-header", ""])
def test_generation_conflict_remains_visible_without_losing_answer(isolated, header):
    chunks = [frame(generation="gen-first"), frame(generation="gen-second", usage={"cost": 0.3}, finish="stop"),
              b"data: [DONE]\n\n"]
    result = run_driver(Wire(chunks, header=header)).model_dump()
    assert result["choices"][0]["message"]["content"] == "answeranswer"
    assert result["_stream_receipt"]["generation_conflict"] is True
    row = ledger_rows(isolated)[0]
    assert row["provider_receipt_binding"]["conflict"]
    assert row["cost_usd"] == 0.3


@pytest.mark.parametrize("header", ["gen-first", ""])
def test_conflicting_error_frame_preserves_binding_conflict(isolated, header):
    from ouroboros.llm_stream import ProviderStreamError
    from ouroboros.openrouter_cost import generation_binding, fetch_generation_receipt

    error_frame = ("data: " + json.dumps({"id": "gen-second", "error": {
        "code": 400, "message": "synthetic conflicting generation"}, "usage": {"cost": 0.3}}) + "\n\n").encode()
    wire = Wire([frame(generation="gen-first"), error_frame], header=header)
    with pytest.raises(ProviderStreamError) as caught:
        run_driver(wire)
    rows = ledger_rows(isolated)
    assert len(rows) == 1
    assert rows[0]["provider_receipt_binding"]["conflict"] == {"observed_generation_id": "gen-second"}
    assert generation_binding(rows[0]) is None
    assert fetch_generation_receipt(isolated, rows[0], target())["status"] == "binding_unavailable"
    assert caught.value.stream_receipt["generation_conflict"] is True
    assert rows[0]["physical_failure"]


def test_a_stream_error_frame_keeps_the_upstreams_own_sentence_for_the_one_reader(isolated):
    """A streamed call meets an upstream's refusal as an SSE error frame: the gateway's wrapper, with the upstream's
    own error (itself an SSE line) inside ``metadata.raw``. The raised error keeps the whole frame, so the one reader
    gives every consumer the upstream's sentence with its speaker; an id is no sentence, and the wrapper alone
    decides nothing."""
    from ouroboros._usage_response import provider_answer
    from ouroboros.llm_stream import ProviderStreamError
    from ouroboros.loop_llm_call import classify_llm_exception

    raw = ('data: {"error":{"code":"invalid_parameter_error","message":"Range of input length should be [1, 983616]",'
           '"type":"invalid_request_error"},"id":"chatcmpl-x"}\n\n')
    error_frame = ("data: " + json.dumps({"error": {"code": 400, "message": "Provider returned error", "metadata": {
        "provider_name": "Alibaba", "raw": raw}}}) + "\n\n").encode()
    with pytest.raises(ProviderStreamError) as caught:
        run_driver(Wire([error_frame]))
    answer = provider_answer(caught.value)
    assert answer.innermost() == ("Alibaba", "Range of input length should be [1, 983616]")
    assert [text for _speaker, text, _history in answer.said] == ["Provider returned error", "Range of input length should be [1, 983616]"]
    classified = classify_llm_exception(caught.value)
    assert (classified.kind, classified.status_code, classified.untyped, classified.basis) == ("bad_request", 400, True, "")
    [row] = ledger_rows(isolated)
    assert row["physical_failure"]["provider_status_code"] == 400


def test_public_chat_without_price_never_fetches_generation(isolated, monkeypatch):
    import requests

    client = LLMClient()
    calls = []

    def unexpected_get(*args, **kwargs):
        pytest.fail("ordinary chat must not make an out-of-band generation GET")

    def create(**kwargs):
        calls.append(kwargs)
        return AssembledResponse({"id": "gen-json", "choices": [{"message": {"role": "assistant", "content": "usable"},
                                                                 "finish_reason": "stop"}],
                                  "usage": {"prompt_tokens": 10, "completion_tokens": 2}})

    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(requests, "get", unexpected_get)
    monkeypatch.setattr(client, "_resolve_remote_target", lambda model: target())
    monkeypatch.setattr(client, "_get_remote_client", lambda route: sdk)
    kwargs = {"messages": [{"role": "user", "content": "hello"}], "model": "vendor/fixture", "max_tokens": 100}
    message, usage = client.chat(**kwargs)
    assert message["content"] == "usable" and len(calls) == 1
    assert usage["cost"] is None and usage["cost_final"] is False
    row = ledger_rows(isolated)[0]
    assert row["state"] == "settled" and row["cost_final"] is False
    assert row["provider_receipt_binding"]["generation_id"] == "gen-json"


@pytest.mark.parametrize("final_counters", [False, True])
def test_native_partial_counters_do_not_become_money(isolated, final_counters):
    start = {"type": "message_start", "message": {"id": "msg-native", "type": "message", "content": [],
                                                 "usage": {"input_tokens": 10, "output_tokens": 1}}}
    events = [start]
    if final_counters:
        events.append({"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                       "usage": {"output_tokens": 9, "cost": 0.4}})
    chunks = [("data: " + json.dumps(event) + "\n\n").encode() for event in events]
    failure = RuntimeError("read failed")
    request = ua.AttemptRequest(model="anthropic::fixture", provider="anthropic", reservation_usd=2.0,
                                drive_root=isolated)
    with pytest.raises(RuntimeError) as caught:
        ua.execute_physical_attempt(request, lambda: consume_stream(Wire(chunks, read_error=failure), native=True))
    assert caught.value is failure
    row = ledger_rows(isolated)[0]
    assert "provider_receipt_binding" not in row
    if final_counters:
        assert row["cost_usd"] == 0.4 and failure.stream_usage["output_tokens"] == 9
    else:
        assert row["state"] == "unresolved" and row.get("cost_usd") is None
        assert getattr(failure, "stream_usage", None) is None


def test_clean_eof_after_finish_still_returns_received_answer(isolated):
    result = run_driver(Wire([frame(usage={"cost": 0.25}, finish="stop")])).model_dump()
    assert result["choices"][0]["message"]["content"] == "answer"
    assert ledger_rows(isolated)[0]["cost_usd"] == 0.25


@pytest.mark.parametrize("start_usage, delta_usage, expected", [
    pytest.param(None, None, None, id="omitted"),
    pytest.param({}, None, {}, id="empty-start"),
    pytest.param(None, {}, {}, id="empty-delta"),
    pytest.param({"input_tokens": 7}, {"output_tokens": 0},
                 {"input_tokens": 7, "completion_tokens": 0}, id="merged-counters"),
])
def test_completed_anthropic_stream_keeps_missing_usage_distinct_from_empty(
        isolated, start_usage, delta_usage, expected):
    message = {"id": "msg-native", "type": "message", "role": "assistant", "content": [], "total_cost_usd": 0.25}
    delta = {"type": "message_delta", "delta": {"stop_reason": "end_turn"}}
    for body, usage in ((message, start_usage), (delta, delta_usage)):
        if usage is not None:
            body["usage"] = usage
    frames = [{"type": "message_start", "message": message}, delta, {"type": "message_stop"}]
    wire = Wire([("data: " + json.dumps(frame_data) + "\n\n").encode() for frame_data in frames])
    request = ua.AttemptRequest(model="anthropic::fixture", provider="anthropic", reservation_usd=2.0,
                                drive_root=isolated)
    ua.execute_physical_attempt(request, lambda: consume_stream(wire, native=True))
    row, = ledger_rows(isolated)
    assert row["state"] == "settled" and row["cost_usd"] == 0.25 and row["cost_final"] is True
    if expected is None:
        assert "provider_token_receipt" not in row
    else:
        assert row["provider_token_receipt"] == expected


NATIVE_COUNTERS = {"input_tokens": 9, "cache_read_input_tokens": 0, "output_tokens": 1}
NATIVE_ERROR = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
NATIVE_DELTA = {"type": "message_delta", "delta": {"stop_reason": "end_turn"}}


def native_start(usage=None, *, price=None):
    message = {"id": "msg-native", "type": "message", "role": "assistant", "content": []}
    if usage is not None:
        message["usage"] = usage
    if price is not None:
        message["total_cost_usd"] = price  # the envelope's own price, never a usage object
    return {"type": "message_start", "message": message}


def native_wire(events, **ending):
    return Wire([("data: " + json.dumps(event) + "\n\n").encode() for event in events], **ending)


def send_native(isolated, wire):
    """One native Messages send through the physical-attempt owner that must fail: its error and ledger row."""
    request = ua.AttemptRequest(model="anthropic::fixture", provider="anthropic", reservation_usd=2.0,
                                drive_root=isolated)
    with pytest.raises(Exception) as caught:
        ua.execute_physical_attempt(request, lambda: consume_stream(wire, native=True))
    row, = ledger_rows(isolated)
    return caught.value, row


@pytest.mark.parametrize("ending", ["socket", "eof", "error-frame"])
@pytest.mark.parametrize("price", [None, 0.25], ids=["unpriced", "envelope-price"])
@pytest.mark.parametrize("usage, expected", [
    pytest.param(None, None, id="no-usage-object"),
    pytest.param({}, {}, id="empty-usage-object"),
    pytest.param({"input_tokens": 9}, {"input_tokens": 9}, id="cache-read-unreported"),
    pytest.param(NATIVE_COUNTERS, {"input_tokens": 9, "cached_tokens": 0, "completion_tokens": 1},
                 id="cache-read-reported-zero"),
])
def test_interrupted_native_stream_reports_observed_counters_apart_from_price(isolated, usage, expected, price, ending):
    """The receipt holds what the wire's actual usage objects said, with or without a price: a reported zero is a
    count, an unreported counter stays unknown, an empty usage object differs from none at all, and an envelope price
    alone invents no usage. The attempt's money is what it was before the receipt existed."""
    from ouroboros.context_attempt_reader import read_attempt

    events = [native_start(usage, price=price), *([NATIVE_ERROR] if ending == "error-frame" else [])]
    wire = native_wire(events, read_error=RuntimeError("synthetic read interrupted") if ending == "socket" else None)
    error, row = send_native(isolated, wire)
    if price is None:  # message_start's counters are a lower bound: they never become money
        assert row["state"] == "unresolved" and row.get("cost_usd") is None and not row.get("cost_final")
        assert getattr(error, "stream_usage", None) is None
        assert all(row.get(key) is None for key in ("prompt_tokens", "completion_tokens", "cached_tokens"))
    else:
        assert row["state"] == "settled" and row["cost_usd"] == price and row["cost_final"] is True
    facts, _ = read_attempt(isolated, "money-task", row["attempt_id"], report_facts=True)
    for exported in (row, facts):
        assert ("provider_token_receipt" in exported) is (expected is not None)
        if expected is not None:
            assert exported["provider_token_receipt"] == expected


@pytest.mark.parametrize("outer,price,expected_cost", [
    ({}, {"cost": 0.4}, 0.4), ({}, {"cost_usd": 0.4}, 0.4), ({"is_byok": True}, {"cost_usd": 0.4}, None),
], ids=["standard", "retail-alias", "outer-wallet"])
def test_interrupted_native_receipt_keeps_the_latest_counter_of_each_frame_beside_the_price(
        isolated, outer, price, expected_cost):
    from ouroboros.context_attempt_reader import read_attempt

    delta = {**NATIVE_DELTA, "usage": {"output_tokens": 9, **price}}
    frames = [{**native_start(NATIVE_COUNTERS), **outer}, delta]
    _, row = send_native(isolated, native_wire(frames, read_error=RuntimeError("synthetic read interrupted")))
    assert (row["state"], row.get("cost_usd"), bool(row.get("cost_final"))) == (
        "settled" if expected_cost is not None else "unresolved", expected_cost, expected_cost is not None)
    expected = {"input_tokens": 9, "cached_tokens": 0, "completion_tokens": 9}
    facts, _ = read_attempt(isolated, "money-task", row["attempt_id"], report_facts=True)
    assert row["provider_token_receipt"] == facts["provider_token_receipt"] == expected


@pytest.mark.parametrize("start_usage, nested, envelope, priced, expected", [
    pytest.param(None, None, {"input_tokens": 13, "cache_read_input_tokens": 0}, True,
                 {"input_tokens": 13, "cached_tokens": 0}, id="envelope-usage-with-price"),
    pytest.param(None, None, {"input_tokens": 13, "cache_read_input_tokens": 0}, False,
                 {"input_tokens": 13, "cached_tokens": 0}, id="envelope-usage-unpriced"),
    pytest.param(None, {"input_tokens": 5, "cache_read_input_tokens": 3, "output_tokens": 2},
                 {"input_tokens": 13, "cache_read_input_tokens": 0}, True,
                 {"input_tokens": 13, "cached_tokens": 0, "completion_tokens": 2}, id="error-detail-then-envelope"),
    pytest.param(NATIVE_COUNTERS, None, {"input_tokens": 13}, True,
                 {"input_tokens": 13, "cached_tokens": 0, "completion_tokens": 1}, id="later-than-message-start"),
])
def test_native_error_frame_usage_reaches_the_receipt_in_wire_order(isolated, start_usage, nested, envelope, priced,
                                                                    expected):
    """An error frame's own usage is an observed usage object like any other (as in Chat): the error's detail first,
    the frame's own object over it, both after earlier frames. Its price is settled apart from the receipt."""
    from ouroboros.context_attempt_reader import read_attempt

    error_frame = {**NATIVE_ERROR, "usage": {**envelope, **({"cost": 0.25} if priced else {})}}
    if nested is not None:
        error_frame["error"] = {**NATIVE_ERROR["error"], "usage": nested}
    _, row = send_native(isolated, native_wire([native_start(start_usage), error_frame]))
    if priced:
        assert row["state"] == "settled" and row["cost_usd"] == 0.25 and row["cost_final"] is True
    else:
        assert row["state"] == "unresolved" and row.get("cost_usd") is None and not row.get("cost_final")
    facts, _ = read_attempt(isolated, "money-task", row["attempt_id"], report_facts=True)
    assert row["provider_token_receipt"] == facts["provider_token_receipt"] == expected


@pytest.mark.parametrize("outer,expected", [({}, 0.03), ({"is_byok": True}, None)], ids=["retail", "wallet"])
def test_native_message_reads_the_gateway_price_with_its_envelope(outer, expected):
    body = {"type": "message", "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
            "usage": {"cost_usd": 0.03}, **outer}
    _, usage = LLMClient()._normalize_anthropic_response(body, target("anthropic"))
    assert ua.usage_from_response(body, provider="anthropic")[1:] == (
        usage["cost"], usage["cost_final"]) == (expected, expected is not None)


def test_native_close_failure_after_terminal_keeps_the_price_and_invents_no_usage(isolated):
    events = [native_start(price=0.25), NATIVE_DELTA, {"type": "message_stop"}]
    _, row = send_native(isolated, native_wire(events, close_error=RuntimeError("synthetic close failure")))
    assert row["state"] == "settled" and row["cost_usd"] == 0.25 and row["cost_final"] is True
    assert "provider_token_receipt" not in row


@pytest.mark.parametrize("ending, start_count, start_cost, final_cost, expected", [
    pytest.param("eof-before-usage", 0, 0, None, None, id="eof-after-content"),
    pytest.param("eof", 1, 0, None, None, id="eof-after-counters"),
    pytest.param("read", 1, 0, None, None, id="read-error-after-counters"),
    pytest.param("close", 1, 0, None, None, id="close-after-content-and-usage"),
    pytest.param("close", 1, 0, 0, 0, id="known-terminal-zero"),
    pytest.param("read", 1, 0.25, None, 0.25, id="known-positive-start-price"),
])
def test_native_compatible_starting_zero_is_not_the_generated_replys_bill(
        isolated, ending, start_count, start_cost, final_cost, expected):
    events = [native_start({"input_tokens": 9, "output_tokens": start_count, "cost": start_cost}),
              {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": "partial"}},
              {"type": "content_block_stop", "index": 0}]
    if ending != "eof-before-usage":
        usage = {"output_tokens": 3, **({"cost": final_cost} if final_cost is not None else {})}
        events.append({**NATIVE_DELTA, "usage": usage})
    if ending == "close":
        events.append({"type": "message_stop"})
    wire = native_wire(events, read_error=httpx.ReadError("synthetic read failure") if ending == "read" else None,
                       close_error=httpx.ReadError("synthetic close failure") if ending == "close" else None)
    error, row = send_native(isolated, wire)
    assert isinstance(error, (IncompleteProviderStream, httpx.ReadError))
    assert error.stream_receipt["model_output_received"] is True
    assert (row["state"], row.get("cost_usd"), bool(row.get("cost_final"))) == (
        "unresolved" if expected is None else "settled", expected, expected is not None)
    assert row["provider_token_receipt"] == {"input_tokens": 9, "completion_tokens": (
        start_count if ending == "eof-before-usage" else 3)}
    assert ua.usage_projection(isolated)["unresolved_upper_bound_usd"] == (2 if expected is None else 0)


@pytest.mark.parametrize("start_cost,late_cost,expected", [
    pytest.param(0, None, None, id="no-terminal-price"),
    pytest.param(0, 0, 0, id="actual-terminal-zero"),
    pytest.param(0.25, None, 0.25, id="known-positive-start-price"),
])
def test_native_completed_reply_does_not_turn_the_starting_zero_into_a_bill(
        isolated, monkeypatch, start_cost, late_cost, expected):
    import requests

    final_usage = {"output_tokens": 3, **({"cost": late_cost} if late_cost is not None else {})}
    wire = native_wire([native_start({"input_tokens": 9, "output_tokens": 1, "cost": start_cost}),
                        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": "answer"}},
                        {"type": "content_block_stop", "index": 0}, {**NATIVE_DELTA, "usage": final_usage},
                        {"type": "message_stop"}])
    calls = []

    def post(url, **_kwargs):
        calls.append(url)
        return wire

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr("ouroboros.pricing.estimate_cost_optional",
                        lambda *a, **kw: pytest.fail("received price evidence must not trigger a fresh lookup"))
    message, usage = LLMClient()._chat_anthropic(
        target("anthropic"), [{"role": "user", "content": "hello"}], None, "none", 100, "auto", stream=True)
    assert calls == ["https://provider.invalid/v1/messages"]
    assert message["content"] == "answer" and usage["completion_tokens"] == 3
    assert (usage["cost"], usage["cost_final"], bool(usage.get("cost_invalid"))) == (
        expected, expected is not None, expected is None)
    row, = ledger_rows(isolated)
    assert (row["state"], row.get("cost_usd"), bool(row.get("cost_final"))) == ("settled", expected, expected is not None)
    assert row["provider_token_receipt"] == {"input_tokens": 9, "completion_tokens": 3}


@pytest.mark.parametrize("complete", [True, False], ids=["message-stop", "eof"])
@pytest.mark.parametrize("first_cost,output,late_price,total,amount,disputed", [
    pytest.param(None, 12, {"cost_usd": .25}, None, .25, False, id="terminal-retail-alias"),
    pytest.param(0, 12, {"cost_usd": .25}, None, .25, False, id="retail-alias-after-counter-growth"),
    pytest.param(0, 5, {"cost_usd": 0}, None, 0, False, id="retail-alias-repeats-zero"),
    pytest.param(0, 12, {}, None, None, False, id="zero-before-counter-growth"),
    pytest.param(0, 12, {}, 0.25, 0.25, False, id="price-after-counter-growth"),
    pytest.param(0, 5, {}, None, 0, False, id="stable-counter-keeps-zero"),
    pytest.param(0, 5, {}, 0.25, None, True, id="stable-counter-conflicting-price"),
    pytest.param(0, 5, {"cost": 0.25}, None, None, True, id="stable-counter-conflicting-usage-price"),
    pytest.param(0.20, 12, {"cost": 0.40}, None, 0.40, False, id="growing-counter-growing-price"),
    pytest.param(0.40, 12, {"cost": 0.20}, None, None, True, id="growing-counter-decreasing-price"),
    pytest.param(0.25, 12, {}, 0, None, True, id="positive-price-cannot-fall-to-zero"),
    pytest.param(0, 12, {"cost": 0}, None, 0, False, id="new-final-zero"),
    pytest.param(None, 12, {"cost": 0, "total_cost": "invalid"}, None, None, False, id="invalid-total-beside-zero"),
])
def test_native_two_deltas_price_the_work_actually_reported(
        isolated, monkeypatch, complete, first_cost, output, late_price, total, amount, disputed):
    import requests

    stop = {**NATIVE_DELTA["delta"], **({"total_cost_usd": total} if total is not None else {})}
    events = [native_start(NATIVE_COUNTERS),
              {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": "answer"}},
              {"type": "content_block_stop", "index": 0},
              {"type": "message_delta", "delta": {}, "usage": {"output_tokens": 5, "cost": first_cost}},
              {"type": "message_delta", "delta": stop, "usage": {"output_tokens": output, **late_price}}]
    monkeypatch.setattr("ouroboros.pricing.estimate_cost_optional",
                        lambda *a, **kw: pytest.fail("received price evidence must not trigger a fresh lookup"))
    if complete:
        events.append({"type": "message_stop"})
        monkeypatch.setattr(requests, "post", lambda *a, **kw: native_wire(events))
        message, usage = LLMClient()._chat_anthropic(
            target("anthropic"), [{"role": "user", "content": "hello"}], None, "none", 100, "auto", stream=True)
        assert message["content"] == "answer" and usage["completion_tokens"] == output
        assert (usage["cost"], usage["cost_final"], bool(usage.get("cost_invalid"))) == (
            amount, amount is not None, amount is None)
        row, = ledger_rows(isolated)
    else:
        error, row = send_native(isolated, native_wire(events))
        assert isinstance(error, IncompleteProviderStream)
    state = "unresolved" if disputed or (not complete and amount is None) else "settled"
    assert (row["state"], row.get("cost_usd"), bool(row.get("cost_final"))) == (state, amount, amount is not None)
    assert row["provider_token_receipt"] == {"input_tokens": 9, "cached_tokens": 0, "completion_tokens": output}
    assert ua.usage_projection(isolated)["unresolved_upper_bound_usd"] == (2 if amount is None else 0)


@pytest.mark.parametrize("usage, expected", [
    pytest.param(None, None, id="no-usage-object"),
    pytest.param({}, {}, id="empty-usage-object"),
    pytest.param(NATIVE_COUNTERS, {"input_tokens": 9, "cached_tokens": 0, "completion_tokens": 1}, id="counters"),
])
def test_completed_native_reply_parked_unresolved_keeps_what_the_wire_said(isolated, monkeypatch, usage, expected):
    """A reply that arrived whole but could not be settled is parked unresolved; its receipt is what it was."""
    from ouroboros.context_attempt_reader import read_attempt

    def refuse(*_args, **_kwargs):
        raise RuntimeError("synthetic settlement failure")

    monkeypatch.setattr(ua, "settle_attempt", refuse)
    wire = native_wire([native_start(usage, price=0.25), NATIVE_DELTA, {"type": "message_stop"}])
    request = ua.AttemptRequest(model="anthropic::fixture", provider="anthropic", reservation_usd=2.0,
                                drive_root=isolated)
    assert ua.execute_physical_attempt(request, lambda: consume_stream(wire, native=True)).model_dump()["content"] == []
    row, = ledger_rows(isolated)
    assert row["state"] == "unresolved" and row.get("cost_usd") is None
    facts, _ = read_attempt(isolated, "money-task", row["attempt_id"], report_facts=True)
    for exported in (row, facts):
        assert ("provider_token_receipt" in exported) is (expected is not None)
        if expected is not None:
            assert exported["provider_token_receipt"] == expected


def test_native_receipt_belongs_to_its_own_attempt():
    from ouroboros.llm_stream import AnthropicAccumulator

    accumulator = AnthropicAccumulator(attempt_id="attempt-a")
    start = native_start({"input_tokens": 9, "cache_read_input_tokens": 0})
    accumulator.accept(start["type"], json.dumps(start))
    assert accumulator.token_receipt.for_attempt("attempt-a") == {"input_tokens": 9, "cached_tokens": 0}
    assert accumulator.token_receipt.for_attempt("attempt-b") is None
    assert AnthropicAccumulator().token_receipt.counts is None  # an older caller names no attempt and saw no usage


def test_interrupted_openrouter_receipt_keeps_latest_counters_separate_from_price(isolated):
    from ouroboros.context_attempt_reader import read_attempt

    failure = RuntimeError("synthetic read interrupted")
    chunks = [frame(usage={"cost": 0.25, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 1}}),
              frame(usage={"prompt_tokens": 7, "completion_tokens": 5}),
              frame(usage={"cached_tokens": 0})]
    with pytest.raises(RuntimeError) as caught:
        run_driver(Wire(chunks, read_error=failure))
    assert caught.value is failure
    row, = ledger_rows(isolated)
    assert row["state"] == "settled" and row["cost_usd"] == 0.25 and row["cost_final"] is True
    expected = {"prompt_tokens": 7, "completion_tokens": 5, "cached_tokens": 0}
    assert {key: row[key] for key in expected} == expected
    facts, _ = read_attempt(isolated, "money-task", row["attempt_id"], report_facts=True)
    assert row["provider_token_receipt"] == facts["provider_token_receipt"] == expected


@pytest.mark.parametrize("close_fails", [False, True], ids=["completed", "close-failed"])
def test_chat_receipt_resolves_aliases_per_frame_after_done(isolated, close_fails):
    from ouroboros.context_attempt_reader import read_attempt

    wire = Wire([
        frame(usage={"cost": 0.25, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 1}}),
        frame(usage={"prompt_tokens": 7, "completion_tokens": 5, "cached_tokens": 0}),
        frame(usage={"cached_tokens": False, "cache_write_tokens": 2**53}, finish="stop"),
        b"data: [DONE]\n\n",
    ], close_error=RuntimeError("synthetic close failure") if close_fails else None)
    if close_fails:
        with pytest.raises(RuntimeError, match="synthetic close failure"):
            run_driver(wire)
    else:
        result = run_driver(wire)
        assert "_chat_usage_receipt" not in result.model_dump()
    row, = ledger_rows(isolated)
    assert row["state"] == "settled" and row["cost_final"] is True and row["cost_usd"] == 0.25
    assert row["cached_tokens"] == 1  # Neither normalization nor the price uses the independent receipt.
    facts, _ = read_attempt(isolated, "money-task", row["attempt_id"], report_facts=True)
    expected = {"prompt_tokens": 7, "completion_tokens": 5, "cached_tokens": 0}
    assert row["provider_token_receipt"] == facts["provider_token_receipt"] == expected


def test_chat_error_frame_receipt_orders_its_detail_before_the_frames_own_object(isolated):
    """The order the native error frame shares (``ChatUsageReceipt.observe_frame``): the error's own usage first,
    the frame's own object over it, and only the counters the frame leaves unsaid stay from the detail."""
    from ouroboros.context_attempt_reader import read_attempt
    from ouroboros.llm_stream import ProviderStreamError

    detail = {"prompt_tokens": 5, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 3}}
    error_frame = ("data: " + json.dumps({"id": "gen-fixture", "usage": {"cost": 0.25, "prompt_tokens": 7, "cached_tokens": 0},
                                          "error": {"code": 400, "message": "synthetic refusal", "usage": detail}})
                   + "\n\n").encode()
    with pytest.raises(ProviderStreamError):
        run_driver(Wire([error_frame]))
    row, = ledger_rows(isolated)
    assert row["state"] == "settled" and row["cost_usd"] == 0.25 and row["cost_final"] is True
    facts, _ = read_attempt(isolated, "money-task", row["attempt_id"], report_facts=True)
    expected = {"prompt_tokens": 7, "completion_tokens": 2, "cached_tokens": 0}
    assert row["provider_token_receipt"] == facts["provider_token_receipt"] == expected


@pytest.mark.parametrize("witnessed", [False, True], ids=["absent-usage", "explicit-empty-usage"])
def test_chat_price_only_envelope_never_synthesizes_a_usage_receipt(isolated, witnessed):
    wire = Wire([b'data: {"total_cost_usd": 0.25}\n\n', frame(usage={} if witnessed else None)],
                read_error=RuntimeError("synthetic read interrupted"))
    with pytest.raises(RuntimeError, match="synthetic read interrupted"):
        run_driver(wire)
    row, = ledger_rows(isolated)
    assert row["state"] == "settled" and row["cost_final"] is True and row["cost_usd"] == 0.25
    assert ("provider_token_receipt" in row) is witnessed
    if witnessed:
        assert row["provider_token_receipt"] == {}


def test_unpriced_chat_interruption_reads_observed_counters_on_the_same_attempt(isolated):
    from ouroboros.context_attempt_reader import read_attempt

    error = RuntimeError("synthetic read interrupted before any price")
    wire = Wire([frame(usage={"prompt_tokens_details": {"cached_tokens": 1}}), frame(usage={"cached_tokens": 0})],
                read_error=error)
    with pytest.raises(RuntimeError) as caught:
        run_driver(wire)
    assert caught.value is error and getattr(error, "stream_usage", None) is None
    row, = ledger_rows(isolated)
    assert row["attempt_id"] == error.stream_receipt["attempt_id"]
    assert row["state"] == "unresolved" and row.get("cost_usd") is None and not row.get("cost_final")
    facts, _ = read_attempt(isolated, "money-task", row["attempt_id"], report_facts=True)
    assert row["provider_token_receipt"] == facts["provider_token_receipt"] == {"cached_tokens": 0}


@pytest.mark.parametrize("usage", [
    {"prompt_tokens": 2}, {"cost": 0.125, "prompt_tokens": 2},
])
def test_other_provider_preserves_price_but_not_partial_counter_settlement(isolated, usage):
    error = RuntimeError("socket read failed")
    with pytest.raises(RuntimeError) as caught:
        run_driver(Wire([frame(usage=usage)], read_error=error), provider="example-provider")
    assert caught.value is error
    row = ledger_rows(isolated)[0]
    assert "provider_receipt_binding" not in row
    if "cost" in usage:
        assert row["cost_usd"] == 0.125 and row["cost_final"] is True
    else:
        assert row["state"] == "unresolved" and row.get("cost_usd") is None


@pytest.mark.parametrize("cost,expected", [(True, None), (-1, None), (float("nan"), None), ("0", 0.0), ("1.25", 1.25)])
def test_public_usage_projects_only_valid_received_money(isolated, monkeypatch, cost, expected):
    monkeypatch.setattr("ouroboros.pricing.estimate_cost_optional",
                        lambda *a, **kw: pytest.fail("received price must not use tariffs"))
    client = LLMClient()
    response = {"id": "gen-json", "choices": [{"message": {"role": "assistant", "content": "usable"}}],
                "usage": {"cost": cost, "prompt_tokens": 10, "completion_tokens": 2}}
    message, usage = client._normalize_remote_response(response, target())
    assert message["content"] == "usable"
    assert usage["cost"] == expected and usage["cost_final"] is (expected is not None)
    assert bool(usage.get("cost_invalid")) is (expected is None)


@pytest.mark.parametrize("cost", [True, -1, float("nan"), float("inf"), "invalid"])
@pytest.mark.parametrize("field", ["cost", "total_cost", "total_cost_usd", "cost_usd"])
def test_public_chat_invalid_price_stays_unknown_with_available_tariff(isolated, monkeypatch, cost, field):
    from ouroboros import loop_llm_call as main
    import requests

    estimates, sends = [], []

    def tariff(*args, **kwargs):
        estimates.append((args, kwargs))
        return 0.75

    body = {"id": "gen-invalid", "choices": [{"message": {"role": "assistant", "content": "usable"},
                                               "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2}}
    (body if field == "total_cost_usd" else body["usage"])[field] = cost

    def create(**kwargs):
        sends.append(kwargs)
        return AssembledResponse(body)

    client = LLMClient()
    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    # These are the module-level tariff bindings the chat path reads.
    for owner in ("ouroboros.pricing", "ouroboros.usage_accounting"):
        monkeypatch.setattr(f"{owner}.estimate_cost_optional", tariff)
    monkeypatch.setattr(requests, "get", lambda *a, **kw: pytest.fail("chat made a metadata GET"))
    monkeypatch.setattr(client, "_resolve_remote_target", lambda model: target())
    monkeypatch.setattr(client, "_get_remote_client", lambda route: sdk)
    kwargs = {"messages": [{"role": "user", "content": "hello"}], "model": "vendor/fixture", "max_tokens": 100}
    message, usage = client.chat(**kwargs)
    assert message["content"] == "usable" and len(sends) == 1
    assert usage["cost"] is None and usage["cost_final"] is False and usage["cost_invalid"] is True
    assert main._normalize_usage_cost(usage, model="vendor/fixture", use_local=False)[0] is None
    row, = ledger_rows(isolated)
    assert row["state"] == "settled" and row["cost_usd"] is None and row["cost_final"] is False
    assert row["prompt_tokens"] == 10 and row["completion_tokens"] == 2
    assert estimates == []


@pytest.mark.parametrize(("field", "price"), [("total_cost", 0.0), ("total_cost_usd", 1.25)])
def test_valid_alternate_price_outranks_invalid_cost(isolated, monkeypatch, price, field):
    body = {"choices": [{"message": {"content": "usable"}}],
            "usage": {"cost": True, "prompt_tokens": 10, "cost_invalid": True}}
    (body if field == "total_cost_usd" else body["usage"])[field] = price
    monkeypatch.setattr("ouroboros.pricing.estimate_cost_optional",
                        lambda *a, **kw: pytest.fail("valid alternate price must not use tariffs"))
    _, usage = LLMClient()._normalize_remote_response(body, target())
    normalized, cost, final = ua.usage_from_response(body)
    assert usage["cost"] == cost == price and usage["cost_final"] is final is True
    assert "cost_invalid" not in usage and "cost_invalid" not in normalized


def test_absent_price_still_permits_tariff_estimate(isolated, monkeypatch):
    from ouroboros.openrouter_attribution import OPENROUTER_BASE_URL

    body = {"choices": [{"message": {"content": "usable"}}],
            "usage": {"prompt_tokens": 10, "cost": None, "cost_invalid": True}}
    monkeypatch.setattr("ouroboros.pricing.estimate_cost_optional", lambda *a, **kw: 0.75)
    _, usage = LLMClient()._normalize_remote_response(body, {**target(), "base_url": OPENROUTER_BASE_URL})
    normalized, cost, final = ua.usage_from_response(body)
    assert usage["cost"] == 0.75 and usage["cost_estimated"] is True and usage["cost_final"] is False
    assert cost is None and final is False
    assert "cost_invalid" not in usage and "cost_invalid" not in normalized


@pytest.mark.parametrize("price,amount,final,basis", [
    pytest.param({}, 0.75, False, None, id="counters-only-estimate"),
    pytest.param({"cost": "invalid", "total_cost": 0.25}, 0.25, True, None, id="valid-alternate"),
    pytest.param({"cost": 0.25, "total_cost": 0.40}, 0.25, True, None, id="same-frame-alias-priority"),
    pytest.param({"cost": 0.125, "is_byok": True, "cost_details": {"upstream_inference_cost": 0.25}},
                 0.375, True, "byok_gateway_plus_upstream", id="complete-byok"),
])
def test_completed_chat_keeps_ordinary_price_sources(isolated, monkeypatch, price, amount, final, basis):
    from ouroboros.openrouter_attribution import OPENROUTER_BASE_URL

    def estimate(*_args, **_kwargs):
        assert not final, "a reported bill must not use the estimator"
        return 0.75

    monkeypatch.setattr(ua, "estimate_cost_optional", estimate)
    monkeypatch.setattr("ouroboros.pricing.estimate_cost_optional", estimate)
    wire = Wire([frame(finish="stop", usage={"prompt_tokens": 9, "completion_tokens": 5, **price}),
                 b'data: {"usage":{"completion_tokens":5}}\n\n', b"data: [DONE]\n\n"])
    request = ua.AttemptRequest(model="vendor/fixture", provider="openrouter", reservation_usd=2, drive_root=isolated)
    response = ua.execute_physical_attempt(request, lambda: consume_stream(wire))
    message, usage = LLMClient()._normalize_remote_response(
        response.model_dump(), {**target(), "base_url": OPENROUTER_BASE_URL}, skip_cost_fetch=True,
        wire_completion=response)
    assert message["content"] == "answer"
    assert (usage["cost"], usage["cost_final"], usage.get("cost_basis")) == (amount, final, basis)
    assert "cost_invalid" not in usage
    row, = ledger_rows(isolated)
    assert (row["state"], row["cost_usd"], row["cost_final"], row.get("cost_basis")) == ("settled", amount, final, basis)
    assert row["cost_estimated"] is (not final)


def test_generation_retention_failure_does_not_destroy_response(isolated, monkeypatch):
    def fail(_generation, **_kwargs):
        raise OSError("synthetic binding write failure")

    monkeypatch.setattr(ua, "bind_provider_generation", fail)
    result = run_driver(Wire([frame(usage={"cost": 0.25}, finish="stop"), b"data: [DONE]\n\n"])).model_dump()
    assert result["choices"][0]["message"]["content"] == "answer"
    assert result["_stream_receipt"]["generation_binding_error"] == "OSError"
    assert ledger_rows(isolated)[0]["cost_usd"] == 0.25


def test_stream_evidence_uses_explicit_attempt_root_before_ambient_scope(isolated):
    from ouroboros.observability import read_call_payload
    from ouroboros.openrouter_cost import binding_for_target

    selected_root = isolated / "selected-attempt"
    request = ua.AttemptRequest(model="vendor/fixture", provider="openrouter", reservation_usd=2.0,
                                drive_root=selected_root, provider_receipt_binding=binding_for_target(target()))
    wire = Wire([frame(usage={"cost": 0.125}, finish="stop"), b"data: [DONE]\n\n"])
    response = ua.execute_physical_attempt(request, lambda: consume_stream(wire))
    row = ledger_rows(selected_root)[0]
    assert row["provider_receipt_binding"]["generation_id"] == "gen-fixture"
    receipt = response.model_dump()["_stream_receipt"]
    assert receipt["attempt_id"] == row["attempt_id"] and "retention_error" not in receipt
    _, payload, _ = read_call_payload(selected_root, task_id="money-task", call_id=f"physical_{row['attempt_id']}_stream")
    assert payload["attempt_id"] == row["attempt_id"]
    assert ledger_rows(isolated) == []


@pytest.mark.parametrize(("error_type", "phase", "cost"), [
    (httpx.ReadError, "close", 0.0), (httpx.ReadTimeout, "read", 1.25),
])
def test_main_does_not_resend_incomplete_response_with_settled_price(isolated, monkeypatch, cost, phase, error_type):
    from ouroboros import loop_llm_call as main

    calls = []
    failure = error_type("socket response incomplete")
    chunks = [frame(usage={"cost": cost}, finish="stop" if phase == "close" else None)]
    if phase == "close":
        chunks.append(b"data: [DONE]\n\n")
    wire = Wire(chunks, read_error=failure if phase == "read" else None,
                close_error=failure if phase == "close" else None)

    class Consumer:
        def chat(self, **kwargs):
            calls.append(kwargs)
            return run_driver(wire)

    monkeypatch.setattr(main, "_prepare_main_messages", lambda messages, **kwargs: messages)
    monkeypatch.setattr(main, "_sleep_within_deadline", lambda *args, **kwargs: True)
    logs = isolated / "logs"
    logs.mkdir(exist_ok=True)
    usage = {}
    message, _ = main.call_llm_with_retry(
        Consumer(), [{"role": "user", "content": "hello"}], "vendor/fixture", [], "low", 2,
        logs, "money-task", 1, None, usage, "task",
    )
    assert message is None and len(calls) == 1
    assert usage["_last_llm_error_kind"] == "provider_outcome_unknown"
    assert usage["_last_llm_retry_same_request"] is False
    rows = ledger_rows(isolated)
    assert len(rows) == 1 and rows[0]["cost_usd"] == cost and rows[0]["cost_final"] is True
    assert rows[0]["physical_failure"]
    assert failure.physical_attempt_capture.state == "settled"


def test_failed_first_stream_binding_recovers_from_failure_receipt(isolated, monkeypatch):
    original, observed = ua.bind_provider_generation, []

    def fail_first(generation, **kwargs):
        observed.append(generation)
        if len(observed) == 1:
            raise OSError("first binding unavailable")
        return original(generation, **kwargs)

    monkeypatch.setattr(ua, "bind_provider_generation", fail_first)
    failure = RuntimeError("socket read failed")
    with pytest.raises(RuntimeError) as caught:
        run_driver(Wire([frame()], read_error=failure))
    assert caught.value is failure
    row = ledger_rows(isolated)[0]
    assert row["provider_receipt_binding"]["generation_id"] == "gen-fixture"
    assert observed == ["gen-fixture", "gen-fixture"]
    assert failure.stream_receipt["generation_binding_error"] == "OSError"
    assert row["state"] == "unresolved" and row["physical_failure"]


def test_raised_json_error_binds_explicit_reservation_without_ambient_capture(isolated):
    from ouroboros.openrouter_cost import binding_for_target

    class BodyError(RuntimeError):
        body = {"id": "gen-raised-json", "error": {"code": 500}}

    selected = isolated / "explicit-root"
    request = ua.AttemptRequest(model="vendor/fixture", provider="openrouter", reservation_usd=2,
                                drive_root=selected, provider_receipt_binding=binding_for_target(target()))
    def send():
        raise BodyError("provider rejected")
    with pytest.raises(BodyError):
        ua.execute_physical_attempt(request, send)
    row = ledger_rows(selected)[0]
    assert row["provider_receipt_binding"]["generation_id"] == "gen-raised-json"
    assert row["physical_failure"] and ledger_rows(isolated) == []
