"""The retry driver distinguishes routing diagnostics from incurred work on the same physical send."""
from __future__ import annotations

import copy

import pytest

from ouroboros.llm_stream import AssembledResponse
from tests._openrouter_wire import completion, http_error, isolated as isolated, payload, rows, run_driver, target


def _metadata(status):
    return {"attempts": [{"provider": "Fixture", "status": status}],
            "endpoints": {"available": [{"selected": True}]}}


@pytest.mark.parametrize("case", ["filter", "effort", "affinity", "body-field"])
def test_openrouter_routing_metadata_keeps_real_wire_repairs(isolated, case):
    body = payload(temperature=0.2, extra_body={"reasoning": {"effort": "high"}, "session_id": "sticky-fixture"})
    body.pop("reasoning_effort")
    expected = copy.deepcopy(body)
    reply = {"code": 400, "metadata": {"provider_name": "Fixture", "raw": {
        "error": {"type": "BadRequestError", "message": "The endpoint refused this request shape"}}}}
    if case == "filter":
        reply = {"code": 404, "message": "No endpoints found that can handle the requested parameters",
                 "metadata": {"failed_routing_step": "Filter by Parameters"}}
        expected.pop("temperature")
    elif case == "effort":
        reply.update(param="reasoning.effort", message="reasoning.effort: Invalid option: expected one of 'low'|'max'")
        expected["extra_body"]["reasoning"]["effort"] = "low"
    elif case == "affinity":
        reply.update(param="session_id", message="Unsupported parameter: session_id")
        expected["extra_body"].pop("session_id")
    else:
        reply.update(param="temperature", message="Unsupported parameter: temperature")
        expected.pop("temperature")
    refused = {"error": reply, "openrouter_metadata": _metadata(reply["code"])}
    received = AssembledResponse(completion())
    calls = []

    def create(**kwargs):
        calls.append(copy.deepcopy(kwargs))
        if len(calls) == 1:
            if case == "body-field":
                return AssembledResponse({**refused, "choices": []})
            raise http_error(reply["code"], refused)
        return received

    assert run_driver(create, body, target(), asynchronous=case in {"affinity", "body-field"}) is received
    assert calls == [body, expected]
    first, second = rows(isolated)
    assert first["attempt_id"] != second["attempt_id"]
    assert first["model"] == second["model"] and first["provider"] == second["provider"]


@pytest.mark.parametrize("usage", [{}, {"completion_tokens": 1}, {"cost": 0.02}], ids=["pre-work", "output", "charge"])
def test_transient_200_body_only_reroutes_before_work(isolated, usage):
    first = AssembledResponse({"error": {"code": 429, "message": "rate limit exceeded"}, "choices": [],
                               "usage": usage, "openrouter_metadata": _metadata(429)})
    second = AssembledResponse(completion())
    request = payload(messages=[{"role": "user", "content": "Begin."},
                               {"role": "assistant", "content": "I started.", "reasoning_details": [
                                   {"type": "reasoning.encrypted", "data": "fixture"}]},
                               {"role": "user", "content": "Continue."}])
    original = copy.deepcopy(request)
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return first if len(calls) == 1 else second

    result = run_driver(create, request, target())
    assert result is (first if usage else second)
    assert len(calls) == len(rows(isolated)) == (1 if usage else 2)
    assert request == original
