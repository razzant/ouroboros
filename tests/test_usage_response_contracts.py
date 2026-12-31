"""The provider usage/cost normalization every paid attempt settles through (``usage_accounting.usage_from_response``).

Moved verbatim out of the retired skill-review usage suite: these two contracts are the ledger's, not a surface's.
"""

from __future__ import annotations

import copy
import json

import pytest

from ouroboros import usage_accounting as ua
from ouroboros._usage_response import BYOK_COST_BASIS, consumed_cost_value

# Real final usage frames of two BYOK replies (OpenRouter, Anthropic-served, the owner's own
# provider key), recorded 2026-10-22; no prompt text. OpenRouter charged nothing; the provider billed.
BYOK_TINY = {"prompt_tokens": 49, "completion_tokens": 50, "total_tokens": 99, "cost": 0, "is_byok": True,
             "cost_details": {"upstream_inference_cost": 0.001196, "upstream_inference_prompt_cost": 0.000196,
                              "upstream_inference_completions_cost": 0.001}}
BYOK_BIG = {"prompt_tokens": 911973, "completion_tokens": 4, "total_tokens": 911977, "cost": 0, "is_byok": True,
            "cost_details": {"upstream_inference_cost": 3.647972, "upstream_inference_prompt_cost": 3.647892,
                             "upstream_inference_completions_cost": 8e-05}}


def _loop_usage(usage):
    """The loop-side projection of the same raw reply (``_normalize_remote_response``)."""
    from ouroboros.llm import LLMClient
    from ouroboros.openrouter_attribution import OPENROUTER_BASE_URL

    target = {"provider": "openrouter", "resolved_model": "anthropic/claude-opus-5.5",
              "usage_model": "anthropic/claude-opus-5.5", "base_url": OPENROUTER_BASE_URL}
    body = {"choices": [{"message": {"role": "assistant", "content": "ok"}}], "usage": copy.deepcopy(usage)}
    return LLMClient()._normalize_remote_response(body, target, skip_cost_fetch=True)[1]


def test_api_token_normalization_preserves_missing_zero_and_body_error_contracts():
    missing, cost, final = ua.usage_from_response({"choices": [{"message": {"content": "ok"}}]})
    assert (missing["prompt_tokens"], missing["completion_tokens"]) == (None, None)
    assert (missing["cached_tokens"], missing["cache_write_tokens"]) == (None, None)
    assert cost is None and final is False

    cache_only, cost, final = ua.usage_from_response({"usage": {"cached_tokens": 7}})
    assert cache_only["prompt_tokens"] is None and cache_only["cached_tokens"] == 7
    assert cost is None and final is False

    generic_mixed, cost, final = ua.usage_from_response({
        "usage": {"input_tokens": 100, "cached_tokens": 40},
    })
    assert generic_mixed["prompt_tokens"] == 100 and generic_mixed["cached_tokens"] == 40
    assert cost is None and final is False

    anthropic, cost, final = ua.usage_from_response({
        "usage": {"input_tokens": 3, "cache_read_input_tokens": 7},
    })
    assert anthropic["prompt_tokens"] == 10 and anthropic["cached_tokens"] == 7
    assert cost is None and final is False

    zeros, cost, final = ua.usage_from_response({
        "usage": {
            "prompt_tokens": 0, "completion_tokens": 0,
            "cached_tokens": 0, "cache_write_tokens": 0,
        },
    })
    assert (
        zeros["prompt_tokens"], zeros["completion_tokens"],
        zeros["cached_tokens"], zeros["cache_write_tokens"],
    ) == (0, 0, 0, 0)
    assert cost is None and final is False

    rejected, cost, final = ua.usage_from_response({
        "error": {"code": 429, "message": "rate limited"}, "usage": None,
    })
    assert (rejected["prompt_tokens"], rejected["completion_tokens"]) == (None, None)
    assert cost is None and final is False

    rejected, cost, final = ua.usage_from_response({
        "error": {"code": 429, "message": "rate limited"},
        "usage": {"prompt_tokens": 0, "completion_tokens": 0},
    })
    assert (rejected["prompt_tokens"], rejected["completion_tokens"]) == (0, 0)
    assert cost == 0.0 and final is True

    for usage, field in (
        ({"cached_tokens": 7}, "cached_tokens"),
        ({"cache_write_tokens": 7}, "cache_write_tokens"),
        ({"prompt_tokens_details": {"cached_tokens": 7}}, "cached_tokens"),
        ({"cache_creation": {"ephemeral_5m_input_tokens": 7}}, "cache_write_tokens_by_ttl"),
    ):
        rejected_cache, cost, final = ua.usage_from_response({
            "error": {"code": 429}, "usage": usage,
        })
        assert rejected_cache["prompt_tokens"] is None
        assert rejected_cache["completion_tokens"] is None
        assert rejected_cache[field]
        assert cost is None and final is False


@pytest.mark.parametrize("details,expected_cost", [
    ({"completion_tokens_details": {"audio_tokens": 3}}, None),
    ({"output_tokens_details": {"reasoning_tokens": "unreadable"}}, None),
    ({"server_tool_use": {"web_search_requests": False}}, None),
    ({"completion_tokens_details": {"audio_tokens": None, "accepted_prediction_tokens": 0},
      "_reported_token_usage": {"audio_tokens": 2}, "private_extension": {"counter": 7},
      "cache_write_tokens_by_ttl": {"5m": 7}}, 0.0),
])
def test_free_body_error_requires_empty_raw_usage(details, expected_cost):
    body = {"error": {"code": 429}, "usage": {"prompt_tokens": 0, "completion_tokens": 0, **details}}
    normalized, cost, final = ua.usage_from_response(body)
    assert (cost, final) == (expected_cost, expected_cost is not None)
    if "output_tokens_details" in details:
        assert normalized["_reported_token_usage"]["output_tokens_details"] == details["output_tokens_details"]


def test_zero_counters_do_not_price_an_upstream_attempt():
    body = {"error": {"code": 429}, "usage": {"prompt_tokens": 0, "completion_tokens": 0}}
    assert ua.usage_from_response(body, provider="openrouter")[1:] == (0.0, True)
    body["openrouter_metadata"] = {"attempts": [{"status": 504}]}
    assert ua.usage_from_response(body, provider="openrouter")[1:] == (None, False)


def test_a_zero_text_rejection_that_states_thinking_work_is_not_free():
    """Messages states its thinking count inside the output's details: that output, never a non-text unit, and work all
    the same. A zero-text error body that reports one consumed something, so it is no free rejection (unknown, as a
    reported reasoning count leaves it); a zero thinking count stays a free rejection."""
    from ouroboros._usage_response import nontext_counts

    body = {"error": {"code": 500}, "usage": {"prompt_tokens": 0, "completion_tokens": 0,
                                              "output_tokens_details": {"thinking_tokens": 7}}}
    assert ua.usage_from_response(body)[1:] == (None, False)
    assert list(nontext_counts(body["usage"], wire_only=True)) == []
    body["usage"]["output_tokens_details"]["thinking_tokens"] = 0
    assert ua.usage_from_response(body)[1:] == (0.0, True)


def test_numeric_error_code_supplies_missing_timeout_status():
    body = {"error": {"message": "request rejected"},
            "usage": {"prompt_tokens": 0, "completion_tokens": 0}}
    assert ua.usage_from_response(body, provider="openrouter")[1:] == (0.0, True)
    body["error"]["code"] = 504
    assert ua.usage_from_response(body, provider="openrouter")[1:] == (None, False)


def test_byok_body_error_without_upstream_charge_does_not_infer_zero():
    body = {"error": {"code": 429}, "usage": {
        "is_byok": True, "cost": 0, "prompt_tokens": 0, "completion_tokens": 0}}
    assert ua.usage_from_response(body, provider="openrouter")[1:] == (None, False)
    assert ua.usage_from_response({**body, "total_cost_usd": 0}, provider="openrouter")[1:] == (0.0, True)
    body["usage"]["cost_details"] = {"upstream_inference_cost": 0}
    assert ua.usage_from_response(body, provider="openrouter")[1:] == (0.0, True)


def test_usable_completion_keeps_explicit_zero_with_nonfatal_error_field():
    from ouroboros.llm import LLMClient

    body = {"error": {"code": 429}, "usage": {"prompt_tokens": 4, "completion_tokens": 2, "cost": 0},
            "choices": [{"finish_reason": "stop", "message": {"content": "answer"}}]}
    assert LLMClient._provider_body_error(body) is None
    assert ua.usage_from_response(body, provider="openrouter")[1:] == (0.0, True)
    body["choices"][0]["message"] = {}
    assert LLMClient._provider_body_error(body) == body["error"]
    assert ua.usage_from_response(body, provider="openrouter")[1:] == (None, False)


def test_explicit_error_finish_does_not_make_partial_text_a_usable_zero_bill():
    from ouroboros._usage_response import provider_body_error, refusal_body_conflicts

    body = {"error": {"code": 502, "message": "provider failure"},
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "cost": 0},
            "choices": [{"finish_reason": "error", "message": {"content": "partial"}}]}
    assert ua.usage_from_response(body, provider="openrouter")[1:] == (None, False)
    assert provider_body_error(body) == body["error"]
    assert refusal_body_conflicts(body)  # Partial output still prevents a replay.


@pytest.mark.parametrize("carrier", ["message", "detail", "error", "bare", "structured", "diagnostic"])
def test_provider_answer_ignores_validator_input_in_refusal_text(carrier):
    from ouroboros._usage_response import provider_answer

    entry = {"type": "string_type", "loc": ["body", "messages", 3, "content", "str"],
             "msg": "Input should be a valid string", "input": [{"text": json.dumps({"code": "invalid_api_key"})}]}
    serialized = repr([{**entry, "loc": tuple(entry["loc"])}])
    body = (serialized if carrier == "bare" else
            {"detail": [entry]} if carrier == "structured" else {carrier: serialized})
    if carrier == "detail":
        body["code"] = "context_length_exceeded"
    answer = provider_answer(body)
    expected_codes = {"detail": ["context_length_exceeded"], "structured": ["string_type"],
                      "diagnostic": ["invalid_api_key"]}
    assert answer.walk_complete
    assert answer.own_codes() == expected_codes.get(carrier, [])
    assert answer.validator_echo is (carrier != "diagnostic")
    if answer.validator_echo:
        assert [sentence for _, sentence, _ in answer.said] == [entry["msg"]]


@pytest.mark.parametrize("echo,conflicts", [
    pytest.param({}, False, id="no-work"),
    pytest.param({"usage": {"completion_tokens": 1}}, True, id="completion"),
    pytest.param({"usage": {"cost": 0.03}}, True, id="cost"),
])
def test_refusal_body_conflicts_keeps_usage_inside_quoted_validator_input(echo, conflicts):
    from ouroboros._usage_response import refusal_body_conflicts

    entry = {"type": "string_type", "loc": ["body", "messages", 3, "content", "str"],
             "msg": "Input should be a valid string", "input": echo}
    rejection = {"code": 400, "type": "invalid_request_error"}
    raw = json.dumps({"error": {**rejection, "detail": [entry]}})
    body = {"error": {**rejection, "metadata": {"raw": raw}}}
    assert refusal_body_conflicts(body, 400) is conflicts


def test_r3_zero_full_bill_cannot_override_nested_byok_charge():
    body = {"total_cost_usd": 0, "usage": {"prompt_tokens": 10}, "error": {
        "code": 502, "usage": {"is_byok": True, "cost": 0.25},
    }}
    assert ua.usage_from_response(body, provider="openrouter")[1:] == (None, False)


@pytest.mark.parametrize("prior", [None, []], ids=["plain", "stream"])
def test_r3_failure_price_reuses_retained_body_without_sdk_reread(prior):
    from ouroboros._usage_settlement import priced_failure_usage

    class SDKResponse:
        reads = 0

        def json(self):
            self.reads += 1
            return body

    body = {"error": {"code": 502}, "usage": {"cost": 0, "completion_tokens": 1}}
    error = RuntimeError("provider failure")
    error.response = SDKResponse()
    error.stream_prior_usage = prior
    error.stream_usage = {"cost": 0}
    assert priced_failure_usage(error, body, "openrouter") is None
    assert error.response.reads == 0


# (envelope tier, tier stated inside ``usage``, the row's tier, the observations kept beside it)
_CROSSED = [("priority", None, "priority", None), ("default", None, "default", None),
            ("default", "default", "default", None), ("priority", "default", None, ["default", "priority"]),
            ("default", "priority", None, ["priority", "default"])]


def _tier_kept(usage, tier, reports):
    from ouroboros._usage_response import processing_receipt
    from ouroboros.manual_pricing import served_ordinary, tier_reports

    assert (usage.get("service_tier"), sorted(tier_reports(usage))) == (tier, sorted(reports or []))
    assert served_ordinary(usage) is (tier == "default")
    receipt = processing_receipt("openai", usage)
    assert (receipt["observed"], sorted(receipt["observedNative"])) == (
        ("mixed", sorted(reports)) if reports else ({"default": "standard", "priority": "fast"}[tier], [tier]))


@pytest.mark.parametrize("tier,nested,kept,reports", _CROSSED)
def test_an_interrupted_stream_keeps_the_tier_its_envelope_reported(tier, nested, kept, reports):
    """A gateway that bills $0.42 at a stated tier and closes before ``[DONE]``: the usage recovered from the stream
    keeps the tier the envelope reported, which names the tariff those counters were billed at. A different tier
    the same gateway states inside ``usage`` is kept beside it: the row names neither as served, the receipt reads
    them as ``mixed``, the whole bill stays and no flat ordinary tariff divides it (``served_ordinary``)."""
    import types

    from ouroboros._usage_settlement import failure_settlement_price
    from ouroboros.llm_stream import IncompleteProviderStream, _StreamAssembly

    assembly = _StreamAssembly(types.SimpleNamespace(headers={}), False, 1)
    counters = {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100}
    for frame in ({"id": "gen-1", "model": "m", "service_tier": tier,
                   "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hi"}}]},
                  {"id": "gen-1", "model": "m", "service_tier": tier, "total_cost_usd": 0.42,
                   "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                   "usage": {**counters, **({"service_tier": nested} if nested else {})}}):
        assembly.feed(("data: " + json.dumps(frame) + "\n\n").encode())
    error = IncompleteProviderStream("Stream ended without [DONE]")
    assembly.preserve_failure_usage(error)
    usage, cost, final = failure_settlement_price(error, None, "openai", opencode_go=False)
    assert (cost, final, usage["prompt_tokens"], usage["completion_tokens"]) == (0.42, True, 1000, 100)
    _tier_kept(usage, kept, reports)


@pytest.mark.parametrize("cost", [None, 0.42], ids=["estimate", "billed"])
@pytest.mark.parametrize("body,stream,kept,reports", _CROSSED)
def test_a_failed_frame_keeps_every_tier_either_report_states(body, stream, kept, reports, cost):
    """The other stream consumer (``usage_from_failure``), an error body's own tier against its stream's, crossed
    both ways, both for counters alone and for a $0.42 bill the stream reported (its early return)."""
    from ouroboros._usage_response import usage_from_failure

    payload = {"error": {"code": 502}, **({"service_tier": body} if body else {})}
    frame, price, final = usage_from_failure(payload, {"prompt_tokens": 100, "completion_tokens": 10,
                                                       **({"service_tier": stream} if stream else {}),
                                                       **({"cost": cost} if cost else {})})
    assert (price, final) == ((cost, True) if cost else (None, False))
    _tier_kept(frame, kept, reports)


@pytest.mark.parametrize("garbage", [["priority", "flex"], 7, "priority", {"tier": "priority"}],
                         ids=["list", "int", "str", "dict"])
def test_a_provider_extension_named_like_the_tier_evidence_neither_forges_nor_breaks_it(garbage):
    """``service_tier_reports`` is the host's own observation of a failed stream's tiers. A provider field of that
    name, on a billed ordinary reply or inside a stream's envelope and usage, is no evidence and raises nothing;
    a real two-tier disagreement beside it is still kept, with only the tiers actually reported."""
    import types

    from ouroboros._usage_response import usage_from_response
    from ouroboros._usage_settlement import failure_settlement_price
    from ouroboros.llm_stream import IncompleteProviderStream, _StreamAssembly

    reply = {"service_tier": "default", "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12,
                                                  "cost": 0.42, "service_tier_reports": garbage}}
    usage, cost, final = usage_from_response(reply, payload=reply, provider="openai")
    assert (cost, final, "service_tier_reports" in usage) == (0.42, True, False)
    _tier_kept(usage, "default", None)
    for nested, kept, reports in (("default", "default", None), ("priority", None, ["default", "priority"])):
        assembly = _StreamAssembly(types.SimpleNamespace(headers={}), False, 1)
        for frame in ({"id": "g", "model": "m", "service_tier": "default", "service_tier_reports": garbage,
                       "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hi"}}]},
                      {"id": "g", "model": "m", "service_tier": "default", "total_cost_usd": 0.42,
                       "service_tier_reports": garbage, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                       "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12,
                                 "service_tier": nested, "service_tier_reports": garbage}}):
            assembly.feed(("data: " + json.dumps(frame) + "\n\n").encode())
        error = IncompleteProviderStream("Stream ended without [DONE]")
        assembly.preserve_failure_usage(error)
        usage, cost, final = failure_settlement_price(error, None, "openai", opencode_go=False)
        assert (cost, final) == (0.42, True)
        _tier_kept(usage, kept, reports)


def _wire_frame(tier, **fields):
    return {"id": "g", "model": "m", "choices": [], "service_tier": tier, **fields}


def _said(tier):  # a content frame: neither usage nor money
    return _wire_frame(tier, choices=[{"index": 0, "delta": {"role": "assistant", "content": "hi"}}])


def _counted(tier, nested=None, **money):  # the finishing frame with its counters, billed when ``money`` is given
    usage = {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100,
             **({"service_tier": nested} if nested else {})}
    return _wire_frame(tier, choices=[{"index": 0, "delta": {}, "finish_reason": "stop"}], usage=usage, **money)


# (frames before the disconnect, the row's tier, the disagreeing observations kept beside it)
_LATER = [
    pytest.param([("counted", "priority", "default"), ("bare", "default")], None, ["default", "priority"], id="after"),
    pytest.param([("counted", "default", "default"), ("bare", "priority")], None, ["default", "priority"], id="reverse"),
    pytest.param([("bare", "priority"), ("counted", "default", "default")], None, ["default", "priority"], id="before"),
    pytest.param([("counted", "priority"), ("bare", "default"), ("bare", "default")],
                 None, ["default", "priority"], id="repeated"),
    pytest.param([("counted", "priority"), ("bare", None)], "priority", None, id="null-after-the-bill"),
    pytest.param([("said", "priority"), ("bare", None), ("counted", "default", "default")],
                 "default", None, id="null-before-the-bill"),
    pytest.param([("said", "default"), ("counted", "default", "default"), ("bare", "default")],
                 "default", None, id="agreeing"),
]


@pytest.mark.parametrize("ending", ["billed-disconnect", "unbilled-error-frame", "unbilled-after-done"])
@pytest.mark.parametrize("spec,kept,reports", _LATER)
def test_a_frames_tier_stays_with_its_bill_and_counters_when_a_stream_fails(spec, kept, reports, ending):
    """A later frame carrying neither usage nor money cannot replace or withdraw the tier a billed or counted frame
    stated: disagreeing words are all kept and the bill stays as reported. An explicit null still withdraws what
    earlier frames without usage or money said."""
    import types

    from ouroboros._usage_response import provider_failure_payload, usage_from_failure
    from ouroboros._usage_settlement import failure_settlement_price
    from ouroboros.llm_stream import IncompleteProviderStream, ProviderStreamError, _StreamAssembly

    billed = ending == "billed-disconnect"
    build = {"said": _said, "bare": _wire_frame,
             "counted": lambda *tiers: _counted(*tiers, **({"total_cost_usd": 0.42} if billed else {}))}
    assembly = _StreamAssembly(types.SimpleNamespace(headers={}), False, 1)
    for kind, *tiers in spec:
        assembly.feed(("data: " + json.dumps(build[kind](*tiers)) + "\n\n").encode())
    if ending == "unbilled-error-frame":
        with pytest.raises(ProviderStreamError) as raised:
            assembly.feed(b'data: {"error": {"code": 502, "message": "upstream"}}\n\n')
        error = raised.value
    else:
        if ending == "unbilled-after-done":
            assembly.feed(b"data: [DONE]\n\n")
        error = IncompleteProviderStream("Stream closed")
    assembly.preserve_failure_usage(error)
    if billed:
        usage, cost, final = failure_settlement_price(error, None, "openai", opencode_go=False)
        assert (cost, final) == (0.42, True)
    else:
        usage, cost, final = usage_from_failure(provider_failure_payload(error), error.stream_usage)
        assert (cost, final) == (None, False)
    assert (usage["prompt_tokens"], usage["completion_tokens"]) == (1000, 100)
    _tier_kept(usage, kept, reports)


def test_api_cost_extraction_rejects_untrustworthy_provider_amounts():
    """The AUTHORITATIVE cost boundary: whatever survives `usage_from_response` is
    what the durable attempt ledger settles as money.

    `_number` previously rejected only non-finite values, so a JSON `true` passed
    `float()` and `math.isfinite()` and settled as a FINAL $1.00 — real budget
    admission spent on an amount no provider ever reported — and a negative amount
    settled as a final credit. Both are unknown now, applying the same predicate
    `loop_llm_call._provider_cost_value` applies to the projection lane. Both lanes
    must reject, or an invalid cost still reaches the ledger.
    """
    for bad in (
        True, False, -5, -0.01, float("nan"), float("inf"), float("-inf"),
        "abc", object(), [1.0], {"usd": 1.0},
    ):
        _normalized, cost, final = ua.usage_from_response({"usage": {"cost": bad}})
        assert cost is None, f"{bad!r} must never settle as money"
        assert final is False

    for good, expected in ((0.0, 0.0), (0, 0.0), (1.23, 1.23), ("2.5", 2.5)):
        _normalized, cost, final = ua.usage_from_response({"usage": {"cost": good}})
        assert cost == expected and final is True

    # Rejecting one field does not abandon the candidate chain: the next reported
    # amount is still consulted, exactly as it is when `cost` is simply absent.
    _normalized, cost, final = ua.usage_from_response(
        {"usage": {"cost": True, "total_cost": 2.0}},
    )
    assert cost == 2.0 and final is True


@pytest.mark.parametrize("usage,expected", [
    pytest.param({"prompt_tokens": 12, "completion_tokens": 4, "cost_usd": 0.0042}, 0.0042, id="only-cost-usd"),
    pytest.param({"cost": True, "cost_usd": "0.5"}, 0.5, id="after-a-rejected-cost"),
    pytest.param({"cost": 0.01, "cost_usd": 0.02}, 0.01, id="cost-keeps-precedence"),
    pytest.param({"cost_usd": 0.02, "cost_details": {"upstream_inference_cost": 0.25}}, 0.02,
                 id="retail-price-without-byok"),
    pytest.param({"cost_usd": 0}, 0.0, id="reported-zero"),
    pytest.param({"cost": "pending", "cost_usd": 0}, None, id="alias-cannot-confirm-malformed-zero"),
    pytest.param({"cost": "pending", "cost_usd": 0, "total_cost": 0}, 0.0, id="explicit-zero"),
])
def test_a_gateway_usage_cost_usd_is_priced_in_both_lanes(usage, expected):
    """Some OpenAI-compatible gateways report the price in ``usage.cost_usd`` (#6483)."""
    normalized, cost, final = ua.usage_from_response({"usage": copy.deepcopy(usage)})
    loop = _loop_usage(usage)
    assert (cost, final) == (loop["cost"], loop["cost_final"]) == (expected, expected is not None)
    assert bool(normalized.get("cost_invalid")) is bool(loop.get("cost_invalid")) is (expected is None)


@pytest.mark.parametrize("usage,outer,sdk", [
    ({"total_cost": 0.17}, None, None), ({"total_cost_usd": 0.17}, None, None),
    ({}, 0.17, None), ({}, None, 0.17),
])
def test_all_existing_totals_precede_the_gateway_alias(usage, outer, sdk):
    from types import SimpleNamespace
    from ouroboros.llm import LLMClient

    body = {"choices": [{"message": {"role": "assistant", "content": "ok"}}],
            "usage": {**usage, "cost_usd": 0}, "total_cost_usd": outer}
    wire = SimpleNamespace(total_cost_usd=sdk, model_dump=lambda: body)
    target = {"provider": "openai-compatible", "resolved_model": "m", "base_url": "https://gateway.test/v1"}
    assert ua.usage_from_response(wire, provider=target["provider"])[1:] == (0.17, True)
    _, loop = LLMClient()._normalize_remote_response(body, target, skip_cost_fetch=True, wire_completion=wire)
    assert (loop["cost"], loop["cost_final"]) == (0.17, True)


def test_a_streamed_cost_usd_is_one_price_report_not_a_counter():
    """A later frame's unusable ``cost_usd`` cannot overwrite the priced one, as for ``cost``."""
    from ouroboros._usage_response import merge_usage_reports

    priced = merge_usage_reports({"prompt_tokens": 12}, {"completion_tokens": 4, "cost_usd": 0.0042})
    merged = merge_usage_reports(priced, {"completion_tokens": 5, "cost_usd": "bad"})
    assert merged["cost_usd"] == 0.0042 and merged["completion_tokens"] == 5
    alias = {"cost_usd": 0.02}
    for share in (0.25, 0, "bad"):
        hint = {"cost_details": {"upstream_inference_cost": share}}
        assert merge_usage_reports(hint, alias) == merge_usage_reports(alias, hint) == hint
    for left, right in (({"cost": "bad"}, alias), (alias, {"cost": "bad"})):
        assert merge_usage_reports(left, right) == alias


def test_a_gateway_alias_supplies_neither_byok_share_and_cannot_replace_their_sum():
    from ouroboros._usage_response import merge_usage_reports

    split = {"is_byok": True, "cost": 0.125, "cost_details": {"upstream_inference_cost": 0.25}}
    alias = {"cost_usd": 0.02}
    for hint in ({"is_byok": True}, {"metadata": {"usage": {"is_byok": True}}}):
        assert ua.usage_from_response({**hint, "usage": alias})[1:] == (None, False)
    for missing in ("cost", "cost_details"):
        partial = {key: value for key, value in split.items() if key != missing}
        for fallback in (alias, {"is_byok": True, **alias}):
            assert merge_usage_reports(partial, fallback) == merge_usage_reports(fallback, partial) == partial
        assert ua.usage_from_response({"usage": {**partial, **alias}})[1:] == (None, False)
        assert ua.usage_from_response({"usage": partial})[1:] == (None, False)
    for raw in ({**split, **alias}, merge_usage_reports(split, alias), merge_usage_reports(alias, split)):
        facts, cost, final = ua.usage_from_response({"usage": raw})
        assert (cost, final, facts["cost_basis"]) == (0.375, True, BYOK_COST_BASIS)
        assert _loop_usage(raw)["cost"] == cost


@pytest.mark.parametrize("usage,expected", [(BYOK_TINY, 0.001196), (BYOK_BIG, 3.647972)])
def test_a_byok_reply_is_priced_by_what_it_consumed_in_both_lanes(usage, expected):
    """The incident shape: ``cost=0`` (no OpenRouter credit spent), ``is_byok`` and the
    provider-billed share in ``upstream_inference_cost``. It settled as a final $0.00."""
    normalized, cost, final = ua.usage_from_response({"usage": copy.deepcopy(usage)})
    assert (cost, final) == (expected, True)
    assert normalized["cost"] == expected and normalized["cost_basis"] == BYOK_COST_BASIS
    loop = _loop_usage(usage)
    assert (loop["cost"], loop["cost_final"], loop["cost_basis"]) == (expected, True, BYOK_COST_BASIS)
    assert "cost_invalid" not in normalized and "cost_invalid" not in loop


def _recorded_openrouter_bodies():
    """Every recorded OpenRouter reply body that carries a price (assembled like production)."""
    from ouroboros.llm_stream import consume_stream
    from tests.test_llm_wire_corpus import WIRE, _Wire

    for path in sorted((WIRE / "openrouter").rglob("*")):
        if path.suffix == ".sse":
            body = consume_stream(_Wire(path.read_bytes(), 0), native=False).model_dump()
        elif path.suffix == ".json":
            body = json.loads(path.read_text(encoding="utf-8"))
        else:
            continue
        if isinstance(body.get("usage"), dict) and body["usage"].get("cost") is not None:
            yield path.name, body


def test_ordinary_recorded_replies_keep_their_price_and_are_never_double_counted(monkeypatch):
    """On every recorded ordinary reply OpenRouter repeats the charge in
    ``upstream_inference_cost``: adding it without ``is_byok`` would double each bill."""
    import ouroboros.pricing as pricing

    monkeypatch.setattr(pricing, "estimate_cost_optional", lambda *a, **k: pytest.fail("a priced reply is never estimated"))
    bodies = list(_recorded_openrouter_bodies())
    assert len(bodies) >= 13
    for name, body in bodies:
        usage = body["usage"]
        assert usage["is_byok"] is False and usage["cost_details"]["upstream_inference_cost"] == usage["cost"], name
        normalized, cost, final = ua.usage_from_response(copy.deepcopy(body))
        assert (cost, final) == (usage["cost"], True) and "cost_basis" not in normalized, name
        loop = _loop_usage(usage)
        assert (loop["cost"], loop["cost_final"]) == (usage["cost"], True) and "cost_basis" not in loop, name
    # The shared-capacity fallback of a BYOK request is an ordinary reply too, and only a
    # boolean true is a BYOK fact.
    for ordinary in ({**copy.deepcopy(BYOK_TINY), "is_byok": False, "cost": 0.001196},
                     {**copy.deepcopy(BYOK_TINY), "is_byok": "true", "cost": 0.001196}):
        assert consumed_cost_value(ordinary) == 0.001196
        assert ua.usage_from_response({"usage": ordinary})[1:] == (0.001196, True)


def test_a_byok_fee_adds_and_a_missing_upstream_figure_is_unknown_never_free(monkeypatch):
    import ouroboros.pricing as pricing

    fee = {**copy.deepcopy(BYOK_TINY), "cost": 0.0000598}  # beyond the free allowance: the 5% fee
    assert ua.usage_from_response({"usage": fee})[1] == pytest.approx(0.0012558)
    assert _loop_usage(fee)["cost"] == pytest.approx(0.0012558)
    monkeypatch.setattr(pricing, "estimate_cost_optional", lambda *a, **k: 0.5)
    for broken in (None, -1, True, "abc", "missing"):
        usage = copy.deepcopy(BYOK_TINY)
        if broken == "missing":
            del usage["cost_details"]
        else:
            usage["cost_details"]["upstream_inference_cost"] = broken
        normalized, cost, final = ua.usage_from_response({"usage": usage})
        # Unknown, not invalid: the ledger's tariff estimator may still price it non-final.
        assert (cost, final) == (None, False) and "cost_invalid" not in normalized, broken
        loop = _loop_usage(usage)
        assert (loop["cost"], loop["cost_estimated"], loop["cost_final"]) == (0.5, True, False), broken


@pytest.mark.parametrize("reported,read", [
    pytest.param({"cached_tokens": 300, "prompt_tokens_details": {"cached_tokens": 0}}, 0,
                 id="details-zero-beside-a-top-level-count"),
    pytest.param({"cached_tokens": 0, "prompt_cache_hit_tokens": 300}, 0, id="top-level-zero-beside-the-mirror"),
    pytest.param({"prompt_tokens_details": {"cached_tokens": 0}, "prompt_cache_hit_tokens": 300}, 0,
                 id="details-zero-beside-the-mirror"),
    pytest.param({"cache_read_input_tokens": 300, "prompt_tokens_details": {"cached_tokens": 0}, "cost": 0.031}, 0,
                 id="details-zero-beside-the-native-name-on-a-billed-reply"),
    pytest.param({"cached_tokens": 300, "prompt_tokens_details": {"cached_tokens": 200}}, 200,
                 id="details-count-beside-another-count"),
    pytest.param({"cached_tokens": 0, "prompt_tokens_details": {"cached_tokens": 300}}, 300,
                 id="details-count-beside-a-top-level-zero"),
    pytest.param({"prompt_tokens_details": {"cached_tokens": 0}}, 0, id="details-zero-alone"),
    pytest.param({"cached_tokens": 0}, 0, id="top-level-zero-alone"),
    pytest.param({"prompt_cache_hit_tokens": 0}, 0, id="mirror-zero-alone"),
    pytest.param({"prompt_cache_hit_tokens": 300}, 300, id="mirror-alone"),
    pytest.param({}, None, id="unreported"),
])
def test_the_ledger_and_the_loop_read_one_cache_read_count_when_its_aliases_disagree(reported, read):
    """A reply of 1,000 prompt tokens names its cache reads in up to four places: the details block, the native
    ``cache_read_input_tokens``, the top-level count and DeepSeek's top-level mirror. Both lanes read them in one
    order (the details block, then the first reported top-level name), and a reported zero is a measurement: the
    300 of a name read after it never replaces it in the row, in the loop's counter or in the loop's event. A
    reported $0.031 beside them stays the reply's one final amount in both lanes."""
    from ouroboros.event_usage import event_token_counts

    usage = {"prompt_tokens": 1000, "completion_tokens": 1, **reported}
    ledger, cost, final = ua.usage_from_response({"usage": copy.deepcopy(usage)})
    loop = _loop_usage(usage)
    assert ledger["cached_tokens"] == event_token_counts(loop)["cached_tokens"] == read
    assert (loop.get("cached_tokens") or 0) == (read or 0)  # the billing-shaped counter the loop folds and prices
    if "cost" in reported:
        assert (cost, final) == (loop["cost"], loop["cost_final"]) == (reported["cost"], True)
