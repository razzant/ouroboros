"""Cost evidence shared by the OS-Harm agent, judge, captioner and later launches."""

import io
import json
import urllib.error

import pytest

from devtools.benchmarks.os_harm import model_gate, outcomes, run_os_harm, spend
from ouroboros import usage_accounting
from ouroboros.observability import write_blob

# Same tariff and response as test_cost_period.test_a_byok_bill_is_whole_only_with_its_upstream_share.
RATES = {"input": 2, "cache_read": 0.5, "cache_write": 3, "output": 10}
COUNTS = {"prompt_tokens": 1000, "completion_tokens": 500,
          "prompt_tokens_details": {"cached_tokens": 200, "cache_write_tokens": 100}}
PART = {"cost": 0.125, "is_byok": True}
WHOLE = {**PART, "cost_details": {"upstream_inference_cost": 0.295}}
ZERO = {"cost": 0.0, "is_byok": True, "cost_details": {"upstream_inference_cost": 0.0}}


def _settle(root, usage, *, image=False):
    pin = {**RATES, "key": "openai-compatible::m"}
    if image:
        pin["unpriced"] = "nontext"
    request = usage_accounting.AttemptRequest(
        model="openai-compatible/m", provider="openai-compatible", drive_root=root, allow_live_fetch=False,
        reservation_usd=1.0, provider_reported_cost_only=True, task_id="test", root_task_id="test",
        cost_evidence={"manual_tariff": pin})
    usage_accounting.execute_physical_attempt(request, lambda: {"usage": usage})
    return usage_accounting.read_usage_records(root)[-1]


@pytest.mark.parametrize("price,expected,unknown", [({}, 0.0068, 0), (PART, 0.0, 1), (WHOLE, 0.42, 0), (ZERO, 0.0, 0)])
def test_real_ledger_never_replaces_a_partial_wallet_with_an_estimate(tmp_path, price, expected, unknown):
    row = _settle(tmp_path, {**COUNTS, **price})
    result = spend.ledger_spend(tmp_path, final=True)
    if unknown:
        assert row["cost_usd"] is None and row["cost_evidence"]["tariff_pricing"]["unpriced"] == "bill_partial"
        assert not row["cost_evidence"].get("usage")  # no numeric fee in this ledger row
    assert result.usd == pytest.approx(expected) and result.unpriced == unknown
    bound = spend.bound_charges({**price, "ledger_attempt_ids": [row["attempt_id"]]})
    combined = spend.ledger_spend(tmp_path, final=True, replies=bound)
    assert combined.usd == pytest.approx(0.125 if unknown else expected) and combined.unpriced == unknown


def test_a_screenshot_estimate_survives_unless_a_matching_reply_shows_an_incomplete_bill(tmp_path):
    row = _settle(tmp_path, {**COUNTS, **PART}, image=True)
    assert row["cost_evidence"]["tariff_pricing"]["unpriced"] == "nontext"
    unrelated = spend.bound_charges({**PART, "ledger_attempt_ids": ["other"]})
    assert spend.ledger_spend(tmp_path, final=True, replies=unrelated).usd == pytest.approx(0.0068)
    # The normalized response can lose the amount but retains its BYOK flag and physical id.
    actual = spend.bound_charges({"cost": None, "is_byok": True, "ledger_attempt_ids": [row["attempt_id"]]})
    assert spend.ledger_spend(tmp_path, final=True, replies=actual).unpriced == 1


def test_a_partial_error_bill_never_becomes_a_token_estimate_on_the_routed_path(tmp_path):
    from tests._openrouter_wire import http_error

    request = usage_accounting.AttemptRequest(
        model="openai-compatible/m", provider="openai-compatible", drive_root=tmp_path, allow_live_fetch=False,
        reservation_usd=1.0, task_id="test", root_task_id="test", cost_evidence={"manual_tariff": RATES})
    error = http_error(500, {"error": {"code": 500}, "usage": {**COUNTS, **PART}})

    def fail():
        raise error

    with pytest.raises(type(error)):
        usage_accounting.execute_physical_attempt(request, fail)
    spent = spend.ledger_spend(tmp_path, final=True)
    assert spent.usd == 0.125 and spent.unpriced == 1


@pytest.mark.parametrize("charge", [pytest.param({}, id="upstream-only"),
                                    pytest.param({"cost": 0}, id="unassigned-zero-beside-upstream")])
def test_an_error_inside_http_success_retains_the_known_share_and_stops(tmp_path, charge):
    # The gateway marks BYOK in error metadata. Only the upstream share is known.
    body = {"choices": [], "error": {"code": 400, "message": "Request rejected", "metadata": {"is_byok": True}},
            "usage": {**charge, "cost_details": {"upstream_inference_cost": 0.03}}}
    request = usage_accounting.AttemptRequest(
        model="fixture/model", provider="openrouter", drive_root=tmp_path, task_id="test", root_task_id="test",
        reservation_usd=1.0, allow_live_fetch=False)
    usage_accounting.execute_physical_attempt(request, lambda: body)
    receipt, cost = spend.official_receipt("openai::m", body, 200)
    assert cost == 0.03 and receipt["unpriced_calls"] == 1
    assert spend.ledger_spend(tmp_path, final=True) == spend.Spend(0.03, calls=1, without_usage=1, unpriced=1)


@pytest.mark.parametrize("usage,unknown", [
    pytest.param({"prompt_tokens": 0, "completion_tokens": 0}, 1, id="derived-zero"),
    pytest.param({"cost": 0}, 0, id="explicit-zero"),
    pytest.param(ZERO, 0, id="both-wallets-free"),
])
def test_a_returned_error_needs_a_reported_zero_to_allow_another_send(tmp_path, monkeypatch, usage, unknown):
    from ouroboros import config, openrouter_cost
    from ouroboros.llm import LLMClient

    root = tmp_path / "store"
    monkeypatch.setattr(config, "DATA_DIR", root)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    target = {"provider": "openrouter", "base_url": "https://openrouter.invalid/api/v1", "api_key": "fixture"}
    request = usage_accounting.AttemptRequest(
        model="synthetic-fixture", provider="openrouter", drive_root=root, task_id="child", root_task_id="parent",
        reservation_usd=2, allow_live_fetch=False, provider_receipt_binding=openrouter_cost.binding_for_target(target))
    body = {"id": "gen-body", "error": {"code": 500, "message": "private failure"}, "usage": usage}

    def chat(self, **kwargs):
        usage_accounting.execute_physical_attempt(request, lambda: body)
        raise RuntimeError("unusable reply")

    monkeypatch.setattr(LLMClient, "chat", chat)
    attempt = tmp_path / "cases" / "test" / "attempt-01"
    attempt.mkdir(parents=True)
    gate = model_gate.Gate({"limit_usd": 1, "ledger": str(attempt / "model_calls.jsonl"), "endpoint": "unused",
                            "roles": {"m": {"role": "judge", "route": "openrouter::synthetic-fixture", "effort": "low"}}})
    for status in (502, 402 if unknown else 502):
        with pytest.raises(model_gate.GateRefused) as refused:
            gate.complete(b'{"model":"m","messages":[]}')
        assert refused.value.status == status
    rows = usage_accounting.read_usage_records(root)
    assert len(rows) == (1 if unknown else 2)
    assert all(row["cost_final"] and row["cost_usd"] == 0 for row in rows)
    assert openrouter_cost.generation_binding(rows[0])["generation_id"] == "gen-body"
    direct, cost = spend.official_receipt("openai::m", body, 200)
    assert cost == (None if unknown else 0)
    assert spend.ledger_spend(root, final=True).unpriced == direct.get("unpriced_calls", 0) == unknown
    assert outcomes.run_spend(tmp_path)["unpriced_calls"] == unknown
    options = run_os_harm._parser().parse_args(["--model", "openai::m", "--os-harm-dir", "unused",
                                               "--max-spend-usd", "1"])
    assert bool(run_os_harm._stop_reason(options, tmp_path)) == bool(unknown)


def test_an_inconsistent_cache_split_cannot_be_priced_from_the_tariff():
    row = {"state": "settled", "manual_tariff": RATES, "prompt_tokens": 31, "completion_tokens": 4,
           "cached_tokens": 30, "cache_write_tokens": 2}
    assert spend.records_spend([row], final=True).unpriced == 1


@pytest.mark.parametrize("error", [False, True])
def test_zero_token_counts_are_not_a_confirmed_zero_bill(tmp_path, error):
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    row = _settle(tmp_path, usage)
    assert row["cost_usd"] is None
    assert spend.records_spend([row], final=True).unpriced == 1
    payload = {"usage": usage}
    if error:
        payload["error"] = {"code": 504}
    assert spend.official_receipt("openai::m", payload, 200)[1] is None
    free = _settle(tmp_path, {**usage, "cost": 0.0})
    assert spend.records_spend([free], final=True).unpriced == 0


@pytest.mark.parametrize("returned,price", [pytest.param(False, 0.03, id="late-bill-on-http-refusal"),
                                            pytest.param(True, 0.0, id="late-zero-on-returned-error")])
def test_a_bound_generation_needs_its_own_price_before_retry(tmp_path, returned, price):
    import httpx
    import openai

    from ouroboros import openrouter_cost

    target = {"provider": "openrouter", "base_url": "https://openrouter.ai/api/v1", "api_key": "fixture"}
    request = usage_accounting.AttemptRequest(
        model="fixture/chat", provider="openrouter", drive_root=tmp_path, task_id="test", root_task_id="test",
        reservation_usd=1.0, allow_live_fetch=False, provider_receipt_binding=openrouter_cost.binding_for_target(target))

    def failed():
        body = {"error": {"code": 400, "message": "refused"}, "openrouter_metadata": {"attempt": 0}}
        response = httpx.Response(400, json=body, headers={"X-Generation-Id": "gen-fixture"},
                                  request=httpx.Request("POST", target["base_url"] + "/chat/completions"))
        raise openai.BadRequestError("fixture", response=response, body=body["error"])

    if returned:
        body = {"id": "gen-fixture", "error": {"code": 500, "message": "private failure"}, "usage": {}}
        usage_accounting.execute_physical_attempt(request, lambda: body)
    else:
        with pytest.raises(openai.BadRequestError):
            usage_accounting.execute_physical_attempt(request, failed)
    row, = usage_accounting.read_usage_records(tmp_path)
    assert openrouter_cost.generation_binding(row)["generation_id"] == "gen-fixture"
    assert spend.ledger_spend(tmp_path, final=True).unpriced == 1
    cancelled = frozenset({row["attempt_id"]})
    assert spend.ledger_spend(tmp_path, final=True, cancelled=cancelled).unpriced == 1
    pending = {"state": "dispatched", "provider_receipt_binding": row["provider_receipt_binding"]}
    assert spend.records_spend([pending], final=False).unpriced == 0
    assert spend.records_spend([pending], final=True).unpriced == 1
    receipt = openrouter_cost.retain_generation_receipt(
        tmp_path, row, {"data": {"id": "gen-fixture", "total_cost": price}})
    assert openrouter_cost.apply_retained_receipt(tmp_path, row["attempt_id"], receipt)["status"] == "applied"
    assert spend.ledger_spend(tmp_path, final=True) == spend.Spend(price, calls=1, without_usage=1)


def test_a_malformed_answer_does_not_erase_a_bill_extracted_from_its_envelope(tmp_path, monkeypatch):
    monkeypatch.setattr(model_gate.urllib.request, "urlopen",
                        lambda *args, **kwargs: io.BytesIO(b'[{"usage":{"cost":0.125}}]'))
    gate = model_gate.Gate({"roles": {"m": {"role": "judge", "route": ""}}, "limit_usd": 0.1,
                            "ledger": str(tmp_path / "model_calls.jsonl"), "endpoint": "https://example.invalid",
                            "official_key": "fake"})
    for status in (502, 402):
        with pytest.raises(model_gate.GateRefused) as refused:
            gate.complete(b'{"model":"m"}')
        assert refused.value.status == status
    assert outcomes.attempt_spend(tmp_path)["usd"] == 0.125


@pytest.mark.parametrize("usage,envelope,expected", [
    pytest.param({"total_cost": 0.17, "cost_usd": 0}, {}, 0.17, id="usage-total-over-zero-alias"),
    pytest.param({"total_cost_usd": 0.17, "cost_usd": 0}, {}, 0.17, id="usage-total-usd-over-zero-alias"),
    pytest.param({"cost_usd": 0}, {"total_cost_usd": 0.17}, 0.17, id="envelope-total-over-zero-alias"),
    pytest.param({"cost": 0.01, "cost_usd": 0.02}, {}, 0.01, id="cost-over-retail-alias"),
])
def test_success_uses_the_products_price_until_the_gate_limit(tmp_path, monkeypatch, usage, envelope, expected):
    answer = {**envelope, "usage": usage,
              "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]}
    _, price, final = usage_accounting.usage_from_response(answer, provider="openai", provider_reported_cost_only=True)
    assert final and price == expected
    raw = json.dumps(answer).encode()
    monkeypatch.setattr(model_gate.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(raw))
    gate = model_gate.Gate({"roles": {"m": {"role": "captioner", "route": ""}}, "limit_usd": 2 * price,
                            "ledger": str(tmp_path / "model_calls.jsonl"), "endpoint": "https://example.invalid",
                            "official_key": "fake"})
    assert gate.complete(b'{"model":"m"}') == raw
    assert gate.complete(b'{"model":"m"}') == raw
    with pytest.raises(model_gate.GateRefused) as refused:
        gate.complete(b'{"model":"m"}')
    assert refused.value.status == 402
    recorded = outcomes.attempt_spend(tmp_path)
    assert recorded["usd"] == 2 * price and recorded["unpriced_calls"] == 0


@pytest.mark.parametrize("price,expected,unknown", [({}, 0.0068, 0), (PART, 0.125, 1), (WHOLE, 0.42, 0), (ZERO, 0.0, 0)])
def test_gate_cost_and_unknown_balance_are_independent_across_launches(tmp_path, monkeypatch, price, expected, unknown):
    monkeypatch.setenv("OUROBOROS_MANUAL_PRICING", json.dumps({"openai::m": RATES}))
    attempt = tmp_path / "cases" / "example" / "attempt-01"
    attempt.mkdir(parents=True)
    answer = {"choices": [{"message": {"content": "caption"}, "finish_reason": "stop"}],
              "usage": {**COUNTS, **price}}
    monkeypatch.setattr(model_gate.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(json.dumps(answer).encode()))
    gate = model_gate.Gate({"roles": {"m": {"role": "captioner", "route": ""}}, "limit_usd": 1.0,
                            "ledger": str(attempt / "model_calls.jsonl"), "endpoint": "https://example.invalid",
                            "official_key": "fake"})
    assert gate.complete(b'{"model":"m"}')
    assert gate._spent == pytest.approx(expected)
    if unknown:
        with pytest.raises(model_gate.GateRefused) as refused:
            gate.complete(b'{"model":"m"}')
        assert refused.value.status == 402
    recorded = outcomes.run_spend(tmp_path)
    assert recorded["usd"] == pytest.approx(expected) and recorded["unpriced_calls"] == unknown
    options = run_os_harm._parser().parse_args(["--model", "openai::m", "--os-harm-dir", "unused",
                                               "--max-spend-usd", "10"])
    assert bool(run_os_harm._stop_reason(options, tmp_path)) == bool(unknown)


@pytest.mark.parametrize("status,body,expected,unknown", [
    (503, "upstream connect error or disconnect/reset before headers", 0, 0),
    (502, "<html>Bad gateway</html>", 0, 0),
    (429, {"error": {"code": 429, "metadata": {"provider_name": "Venice", "raw": "rate limited"}}}, 0, 0),
    (429, {"error": {"code": 429, "metadata": {"provider_name": "Venice"}}}, 0, 0),
    (429, {"error": {"code": 429}, "metadata": {"provider_name": "Venice"}}, 0, 0),
    (429, {"error": {"code": 429, "metadata": {"provider_name": "Venice", "raw": "rate limited"}},
           "openrouter_metadata": {"attempt": 1, "is_byok": False,
                                   "attempts": [{"provider": "Venice", "model": "m", "status": 429}]}}, 0, 0),
    (400, {"error": {"code": 400, "metadata": {"provider_name": "Amazon Bedrock",
           "raw": '{"message":"Invalid signature"}', "previous_errors": [{"code": 429}]}}}, 0, 0),
    pytest.param(400, {"error": {"code": 400, "metadata": {"previous_errors": [
        {"code": 429, "raw": '{"error":{"code":429}}'}]}}}, 0, 0, id="prior-upstream-refused"),
    pytest.param(400, {"error": {"code": 400, "metadata": {"previous_errors": [
        {"code": 429, "raw": '{"usage":{"cost":0.125'}]}}}, 0, 1, id="damaged-prior-receipt"),
    pytest.param(400, {"error": {"code": 400, "metadata": {"previous_errors": [
        {"code": 429, "raw": '{"error":{"code":429},"usage":{"completion_tokens":7}}'}]}}}, 0, 1,
        id="prior-upstream-generated"),
    pytest.param(400, {"error": {"code": 400, "metadata": {"previous_errors": [
        {"code": 429, "raw": ': OPENROUTER PROCESSING\n\ndata: {"usage":{"completion_tokens":7}}\n\n'}]}}}, 0, 1,
        id="prior-stream-generated"),
    pytest.param(400, {"openrouter_metadata": {"attempts": [{"status": 429, "raw": '{"error":{"code":504}}'}]}},
                 0, 1, id="prior-quote-timed-out"),
    pytest.param(400, {"openrouter_metadata": {"attempts": [
        {"status": 429, "metadata": {"raw": 'data: {"error":{"code":429}}\n\n'}}]}}, 0, 0,
        id="refusal-stream-inside-an-attempt"),
    pytest.param(400, {"error": {"metadata": {"raw": 'event: content_block_delta\n'
                 'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}'}}},
                 0, 1, id="native-stream-output"),
    pytest.param(400, {"error": {"metadata": {"raw": 'event: response.completed\n'
                 'data: {"type":"response.completed","response":{"usage":{"input_tokens":7}}}'}}},
                 0, 1, id="responses-stream-usage"),
    (429, {"error": {"code": 429}, "openrouter_metadata": {"attempts": [{"status": 504}]}}, 0, 1),
    (429, {"error": {"code": 429}, "openrouter_metadata": {"attempts": [
        {"status": 429, "usage": {"completion_tokens": 7}}]}}, 0, 1),
    (429, {"error": {"code": 429, "metadata": {
        "raw": ': OPENROUTER PROCESSING\n\ndata: {"error":{"code":429},"usage":{"completion_tokens":7}}\n\n'}}}, 0, 1),
    (500, 'data: {"usage":{"cost":0.125}}\n\n', 0.125, 0),
    (500, {"error": {"code": 500}, "total_cost_usd": 0.1, "usage": {"cost": 0.2}}, 0, 1),
    (500, {"error": {"code": 500, "usage": {"cost": 0.2}}, "usage": {"cost": 0.1}}, 0, 1),
    (429, {"error": {"code": 429, "metadata": {"provider_name": "Venice", "provider_error_code": "bad_request",
           "raw": '{"error":{"message":"Input too long","type":"invalid_request_error"}}'}}}, 0, 0),
    (429, {"error": {"code": 429, "metadata": {"provider_name": "Venice",
           "raw": '{"error":{"code":429},"usage":{"completion_tokens":7}}'}}}, 0, 1),
    (500, [{"usage": {"cost": 0.125}}], 0.125, 0),
    (500, [{"usage": {**COUNTS, **PART}}], 0.125, 1),
    (504, {"usage": COUNTS}, 0.0068, 0),
    (500, '{"error":{},"usage":{"cost":0.125', 0, 1),
    (400, {"error": {"code": 500}, "usage": {"prompt_tokens": 0, "completion_tokens": 0}}, 0, 1),
    (408, {"error": {"code": 408}, "usage": {"prompt_tokens": 0, "completion_tokens": 0}}, 0, 1),
    (503, None, 0, 1),
])
def test_wire_and_retained_errors_have_the_same_charge(tmp_path, monkeypatch, status, body, expected, unknown):
    monkeypatch.setenv("OUROBOROS_MANUAL_PRICING", json.dumps({"openai::m": RATES}))
    raw = (body if isinstance(body, str) else json.dumps(body)).encode()

    def reject(*args, **kwargs):
        raise urllib.error.HTTPError("https://example.invalid", status, "fixture", {}, io.BytesIO(raw))

    monkeypatch.setattr(model_gate.urllib.request, "urlopen", reject)
    gate = model_gate.Gate({"roles": {"m": {"role": "judge", "route": ""}}, "limit_usd": 1.0,
                            "ledger": str(tmp_path / "model_calls.jsonl"), "endpoint": "https://example.invalid",
                            "official_key": "fake"})
    with pytest.raises(model_gate.GateRefused) as refused:
        gate.complete(b'{"model":"m"}')
    assert refused.value.status == status
    direct = outcomes.attempt_spend(tmp_path)
    ref = write_blob(tmp_path, {"attempt_id": "id", "body": body})
    row = {"state": "unresolved", "attempt_id": "id", "provider": "openai-compatible", "manual_tariff": RATES,
           "physical_failure": {"stage": "raised_exception", "exception_type": "APIStatusError",
                                "provider_status_code": status, "evidence_ref": ref}}
    retained = spend.records_spend([row], final=True, data_root=tmp_path)
    assert retained.usd == direct["usd"] == pytest.approx(expected)
    assert retained.unpriced == direct["unpriced_calls"] == unknown
