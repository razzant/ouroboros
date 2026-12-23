"""#1886: an explicit provider timeout that ends a configured API child's stream after model output.

Owner decision 21.10.2026 (answer B): one automatic repeat on the same configured model; if that
repeat does not answer, the child ends without another call and its parent decides. Every check here
feeds scripted SSE bytes to the real stream parser inside the real ``LLMClient`` send and its physical
attempt ledger; the round, loop and parent-reader checks run the real retry owner, child loop terminal
and ``get_task_result`` / ``wait_task`` / ``wait_tasks`` consumers. No provider, engine or socket is used.
"""
from __future__ import annotations

import json
import queue
import re
import socket
import time
from types import SimpleNamespace

import pytest

import ouroboros.loop_llm_call as call_mod
from ouroboros import usage_accounting as ua
from ouroboros.llm import LLMClient
from ouroboros.llm_stream import ProviderStreamError, consume_stream
from ouroboros.loop import run_llm_loop
from ouroboros.loop_llm_call import TIMEOUT_REPEAT_KEY, call_llm_with_retry, provider_no_call_source
from ouroboros.tools.registry import ToolRegistry
from tests._usage_store_testing import ledger_rows
from tests._shared import saved_settings

MODEL = "vendor/fixture-model"
CHILD, PARENT = "child-1886", "parent-1886"
DONE = b"data: [DONE]\n\n"
KEEPALIVE = b": OPENROUTER PROCESSING\n\n"


def chunk(delta=None, *, finish=None, usage=None, gen="gen-1"):
    body = {"id": gen}
    if delta is not None or finish is not None:
        body["choices"] = [{"index": 0, "delta": delta or {}, "finish_reason": finish}]
    if usage is not None:
        body["usage"] = usage
    return ("data: " + json.dumps(body) + "\n\n").encode()


def error_frame(code=504, error_type="timeout", gen="gen-1"):
    """OpenRouter's terminal SSE error frame (#1886 recorded it with code 504, error_type timeout)."""
    error = {"message": "Upstream idle timeout exceeded", **({"code": code} if code is not None else {})}
    if error_type:
        error["metadata"] = {"error_type": error_type}
    return ("data: " + json.dumps({"id": gen, "provider": "Upstream", "choices": [], "error": error}) + "\n\n").encode()


def call_start(arguments=""):
    return chunk({"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                                  "function": {"name": "write_file", "arguments": arguments}}]})


# Typed model output before the frame: each arms the policy.
OUTPUT = {
    "content": [chunk({"role": "assistant", "content": "Partial finding"})],
    "reasoning": [chunk({"role": "assistant", "reasoning": "Comparing the two sources"})],
    "reasoning_text": [chunk({"reasoning_details": [{"type": "reasoning.text", "text": "step one", "index": 0}]})],
    "reasoning_summary": [chunk({"reasoning_details": [{"type": "reasoning.summary", "summary": "plan", "index": 0}]})],
    "encrypted_reasoning": [chunk({"reasoning_details": [
        {"type": "reasoning.encrypted", "id": "rs_1", "format": "fmt", "data": "QUJDREVG", "index": 0}]})],
    "tool_arguments": [call_start(), chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"path": "rep'}}]})],
}
# Containers, identities and keep-alives before the frame: none is model output.
NO_OUTPUT = {
    "nothing": [],
    "role_only": [chunk({"role": "assistant"})],
    "id_only": [chunk()],
    "usage_only": [chunk(usage={"prompt_tokens": 40, "completion_tokens": 0})],
    "keepalives": [KEEPALIVE, KEEPALIVE, KEEPALIVE],
    "empty_content": [chunk({"role": "assistant", "content": ""})],
    "blank_content": [chunk({"content": " \n"})],
    "name_only_tool_start": [call_start()],
    "encrypted_id_only": [chunk({"reasoning_details": [
        {"type": "reasoning.encrypted", "id": "rs_1", "format": "fmt", "index": 0}]})],
}


class Wire:
    """One scripted HTTP stream: the bytes the provider sent, then optionally a socket failure."""

    def __init__(self, *chunks, read_error=None, on_read=None):
        self.chunks, self.read_error, self.headers, self.closed = list(chunks), read_error, {}, 0
        self.on_read = on_read

    def iter_bytes(self):
        if self.on_read is not None:
            self.on_read()
        yield from self.chunks
        if self.read_error is not None:
            raise self.read_error

    def close(self):
        self.closed += 1


def ok_wire(text="Recovered answer.", gen="gen-ok"):
    return Wire(chunk({"role": "assistant", "content": text}, gen=gen),
                chunk({}, finish="stop", usage={"prompt_tokens": 12, "completion_tokens": 3, "cost": 0.01}, gen=gen), DONE)


def timeout_wire(*prefix, code=504, error_type="timeout", gen="gen-1"):
    """One generation's chunks (all carrying ``gen``) ending in the provider's error frame."""
    frames = [frame.replace(b'"id": "gen-1"', f'"id": "{gen}"'.encode()) for frame in (prefix or OUTPUT["reasoning"])]
    return Wire(*frames, error_frame(code, error_type, gen=gen))


class WireLLM(LLMClient):
    """The real client; only the OpenRouter endpoint object is scripted. Each ``create`` is one physical send."""

    def __init__(self, *wires):
        super().__init__(api_key="fixture-key")
        self.wires, self.sent = list(wires), []
        self._endpoint = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=self._create)))

    def default_model(self):
        return MODEL

    def _get_remote_client(self, target):
        return self._endpoint

    def _make_no_proxy_client(self, target, timeout=None):
        return self._endpoint, None

    def _create(self, **kwargs):
        self.sent.append(kwargs)
        wire = self.wires.pop(0) if self.wires else ok_wire()
        if isinstance(wire, BaseException):
            raise wire
        return wire


def refused_connect():
    """The OpenAI SDK's shape for a connect that failed before any request byte left the host."""
    import httpx

    try:
        raise RuntimeError("Connection error.") from httpx.ConnectError("connection refused")
    except RuntimeError as exc:
        return exc


@pytest.fixture
def wire_env(tmp_path, monkeypatch):
    """Isolated money and evidence roots, offline pricing and a socket trap."""
    import ouroboros.pricing as pricing
    import ouroboros.request_wire_contract as wire_contract

    dialed = []

    def refuse(*args, **_kwargs):
        dialed.append(args)
        raise OSError("network is not available to this test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(wire_contract, "canonical_wire_evidence_root", lambda: tmp_path)
    monkeypatch.setattr(pricing, "estimate_cost_optional", lambda *a, **k: None)
    monkeypatch.setattr(pricing, "_fetch_live_rows", lambda *a, **k: {})
    monkeypatch.setattr(ua, "_reservation_cost", lambda request: 1.0)
    monkeypatch.setattr(LLMClient, "_get_supported_parameters", lambda *a, **k: None)
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-key")
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    saved_settings(monkeypatch, tmp_path, OUROBOROS_MODEL_FALLBACKS="")  # a saved blank: no chain
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)
    (tmp_path / "logs").mkdir()
    # The child bills as its own root here; the parent link is the stored task row's (``deliver_to_parent``).
    with ua.usage_scope(ua.UsageScope(drive_root=tmp_path, task_id=CHILD, root_task_id=CHILD)):
        yield tmp_path
    assert dialed == []


@pytest.fixture
def sleeps(monkeypatch):
    slept = []
    monkeypatch.setattr(call_mod, "_sleep_within_deadline", lambda sec, _deadline, **_kw: (slept.append(sec), True)[1])
    return slept


def attempts(root):
    return [row for row in ledger_rows(root) if row.get("kind") == "attempt"]


def events(root, kind):
    """``root`` is the drive whose ``logs/events.jsonl`` the call wrote (the child's own drive in loop tests)."""
    path = root / "logs" / "events.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    return [row for row in rows if row.get("type") == kind]


def round_call(llm, root, usage, *, child=True, round_idx=1, deadline_ts=None):
    return call_llm_with_retry(llm, [{"role": "user", "content": "research"}], MODEL, None, "low", 3, root / "logs",
                               CHILD, round_idx, None, usage, "task", deadline_ts=deadline_ts, configured_api_child=child)


# ---------------------------------------------------------------- the decoder's typed facts


def _stream_error(*frames):
    with pytest.raises(ProviderStreamError) as caught:
        consume_stream(Wire(*frames))
    return caught.value


@pytest.mark.parametrize("error,expected", [
    ({"code": 504, "message": "Upstream idle timeout exceeded"}, True),
    ({"code": 502, "metadata": {"error_type": "timeout"}}, True),  # the provider's own typed field
    ({"code": 502, "message": "Upstream idle timeout exceeded"}, False),  # prose is never read
    ({"code": 503, "message": "timeout"}, False),
    ({"code": 429, "message": "timed out"}, False),
    ({"code": "504"}, False),  # not an HTTP-shaped code
    ({"type": "api_error", "message": "timeout"}, False),
])
def test_explicit_timeout_reads_only_typed_frame_fields(error, expected):
    assert ProviderStreamError({"error": error}).explicit_timeout is expected


@pytest.mark.parametrize("name", sorted(OUTPUT))
def test_model_output_counts_text_reasoning_encrypted_data_and_tool_arguments(wire_env, name):
    failure = _stream_error(*OUTPUT[name], error_frame())
    assert failure.stream_receipt["model_output_received"] is True and failure.explicit_timeout is True


@pytest.mark.parametrize("name", sorted(NO_OUTPUT))
def test_roles_ids_usage_keepalives_and_empty_starts_are_not_model_output(wire_env, name):
    failure = _stream_error(*NO_OUTPUT[name], error_frame())
    assert failure.stream_receipt["model_output_received"] is False


@pytest.mark.parametrize("events_,expected", [
    ([{"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}], False),
    ([{"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "t", "name": "n", "input": {}}}], False),
    ([{"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
      {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hi"}}], True),
    ([{"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "t", "name": "n", "input": {}}},
      {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": "{\"a\""}}], True),
])
def test_native_accumulator_applies_the_same_output_rule(events_, expected):
    from ouroboros.llm_stream import AnthropicAccumulator

    accumulator = AnthropicAccumulator()
    for event in [{"type": "message_start", "message": {"id": "m", "content": []}}, *events_]:
        accumulator.accept(event["type"], json.dumps(event))
    assert accumulator.output_received() is expected


def test_durable_error_row_carries_the_typed_facts(wire_env, sleeps):
    llm, usage = WireLLM(timeout_wire(*OUTPUT["content"], gen="gen-first"), ok_wire()), {}
    assert round_call(llm, wire_env, usage)[0]["content"] == "Recovered answer."
    (row,) = events(wire_env, "llm_api_error")
    assert (row["error_kind"], row["status_code"], row["retry_same_request"]) == ("provider_transient", 504, True)
    assert row["explicit_timeout"] is True and row["model_output_received"] is True and row["generation_id"] == "gen-first"
    assert row["physical_attempt_id"] == attempts(wire_env)[0]["attempt_id"]
    assert "Partial finding" not in json.dumps(row)  # identifiers and types only, never the partial text


# ---------------------------------------------------------------- the round's one repeat


def test_first_timeout_then_success_sends_exactly_twice_and_keeps_the_failed_attempt(wire_env, sleeps):
    llm, usage = WireLLM(timeout_wire(), ok_wire()), {}
    msg, _cost = round_call(llm, wire_env, usage)
    assert msg["content"] == "Recovered answer." and len(llm.sent) == 2 and len(sleeps) == 1 and 3.0 <= sleeps[0] <= 5.0
    rows = attempts(wire_env)
    assert len({row["attempt_id"] for row in rows}) == 2 and rows[0]["physical_failure"]
    assert rows[-1]["state"] == "settled" and rows[-1]["cost_usd"] == 0.01
    assert TIMEOUT_REPEAT_KEY not in usage and usage["llm_call_refs"][0]["explicit_timeout"] is True
    # The same request on the same model, route and session affinity: nothing about the send changed.
    assert {k: v for k, v in llm.sent[0].items() if k != "timeout"} == {k: v for k, v in llm.sent[1].items() if k != "timeout"}


@pytest.mark.parametrize("mode", ["max", "low"], ids=["exact-max-ask", "ordinary-child"])
def test_timeout_repeat_keeps_the_reduced_cap_and_the_original_routing(wire_env, sleeps, monkeypatch, mode):
    import httpx
    from openai import APIStatusError
    from ouroboros.capability_evidence import utc_now_iso
    from ouroboros.context_window import WindowLimit, WindowRecord
    from ouroboros.llm_attempt import recipient_scope
    from ouroboros.model_wait import task_model_wait_scope
    from ouroboros.physical_attempt_context import OBSERVED, observe_dispatch
    from ouroboros.pricing import PricingSchedule
    from ouroboros.primary_route_observation import failed_attempt_facts
    from ouroboros.response_limits import ResponseLimit
    from ouroboros.subagent_bootstrap import bootstrap_before_context, is_configured_api_child
    from ouroboros.task_results import write_task_result

    monkeypatch.delenv("OUROBOROS_OR_PROVIDER", raising=False)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(wire_env))
    monkeypatch.setattr("ouroboros.config.DATA_DIR", wire_env)
    error = {"type": "invalid_request_error", "message": "Invalid max_tokens value, the valid range of max_tokens is [1, 393216]"}
    response = httpx.Response(400, json={"error": error}, request=httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions"))
    llm = WireLLM(APIStatusError("output refused", response=response, body=error), timeout_wire(), ok_wire())
    scope, at = recipient_scope(llm._resolve_remote_target(MODEL)), utc_now_iso()
    total = WindowLimit(1_048_576, "total", "provider_metadata", at)
    ctx = ua.PhysicalAttemptContext(f"owner_{mode}", mode, "fresh_route_usage", scope, "round", None,
        total.tokens, False, False, measurement_density=1.0, window_observation_fp=scope,
        window_record=WindowRecord(scope, total=total, reserve=65_536))
    catalog = {name: PricingSchedule((0.5, 0.05, None, 2.0), source={
        "tag": name, "endpoint_tag": name, "provider_name": name, "status": 0,
        "context_length": total.tokens, "max_completion_tokens": cap,
    }) for name, cap in (("small", 131_072), ("wide", 524_288))}
    monkeypatch.setattr("ouroboros.pricing._read_endpoint_catalog", lambda *_a, **_kw: catalog)
    monkeypatch.setattr("ouroboros.response_limits.response_limit_for_target",
                        lambda *_a, **_kw: ResponseLimit(524_288, "confirmed", "owner_ack", at, route_fp=scope))
    usage, requested, priced = {}, [], []
    record = call_mod.record_main_request
    monkeypatch.setattr(call_mod, "record_main_request", lambda *a, **kw: (requested.append(kw["max_tokens"]), record(*a, **kw))[1])

    def price(request, **_kw):
        priced.append((request.max_completion_tokens, (request.sealed_layout.get("route_drop") or {}).get("drop_code")))
        return request.max_completion_tokens / 524_288

    monkeypatch.setattr(ua, "_reservation_cost", price)

    def heard(capture):
        if mode == "max" and capture.state in OBSERVED:
            usage.setdefault(call_mod.MAX_ASK_ATTEMPTS_KEY, {})[capture.attempt_id] = capture.candidate_raw_sha256

    # The selected API child's saved mind layer must yield for 524,288; it fits the reduced send, but that alone
    # cannot select it for a repeat of the already composed provider request.
    tool_ctx = ToolRegistry(repo_dir=wire_env, drive_root=wire_env)._ctx
    configured = {"route": {"kind": "api_model"}, "route_options": {"only": ["small"]}, "route_options_route": MODEL}
    task = {"id": CHILD, "type": "task", "parent_task_id": PARENT, "root_task_id": PARENT,
            "configured_subagent": configured}
    write_task_result(wire_env, PARENT, "running", root_task_id=PARENT)
    write_task_result(wire_env, CHILD, "running", parent_task_id=PARENT, root_task_id=PARENT,
                      delegation_role="subagent")
    tool_ctx.task_id = CHILD
    tool_ctx.task_metadata = task
    bootstrap_before_context(tool_ctx, task, object())
    assert is_configured_api_child(tool_ctx)
    messages = [{"role": "system", "content": "Preserve the evidence."}, {"role": "user", "content": "research"}]
    with (ua.usage_scope(ua.UsageScope(drive_root=wire_env, task_id=CHILD, root_task_id=PARENT)),
          task_model_wait_scope(task=task, drive_root=wire_env, event_queue=None, worker_slot_held=False,
                                owner_control=lambda: "") as waiter, observe_dispatch(heard)):
        waiter.tool_context = tool_ctx
        msg, _cost = call_llm_with_retry(llm, messages, MODEL, None, "low", 3,
            wire_env / "logs", CHILD, 1, None, usage, "task", max_tokens=524_288,
            configured_api_child=is_configured_api_child(tool_ctx), physical_context=ctx)
    assert msg["content"] == "Recovered answer." and len(sleeps) == 1 and TIMEOUT_REPEAT_KEY not in usage
    assert requested == [524_288, 524_288]
    assert [post["max_tokens"] for post in llm.sent] == [cap for cap, _ in priced] == [524_288, 131_072, 131_072]
    assert priced[0][1] == priced[2][1] == "pool_window_too_small"  # not a silently ignored child-layer fixture
    assert all("only" not in post["extra_body"].get("provider", {}) for post in llm.sent)
    assert len({post["extra_body"]["session_id"] for post in llm.sent}) == 1
    assert {k: v for k, v in llm.sent[1].items() if k != "timeout"} == {k: v for k, v in llm.sent[2].items() if k != "timeout"}
    rows = attempts(wire_env)
    assert len({row["attempt_id"] for row in rows}) == 3 and rows[1]["state"] == "unresolved" and rows[2]["state"] == "settled"
    assert [row["reservation_upper_bound_usd"] for row in rows] == [1.0, 0.25, 0.25]
    failure, = (row for row in usage["llm_call_refs"] if row.get("explicit_timeout"))
    assert failure["physical_attempt_id"] == rows[1]["attempt_id"]
    facts = failed_attempt_facts({**usage, "_last_llm_failure": failure}, MODEL, False)
    assert "sent reply allowance 131,072" in facts and "524,288" not in facts


def test_a_code_less_typed_timeout_frame_earns_the_same_one_repeat(wire_env, sleeps):
    """No HTTP-shaped code (a ``stream_rejected`` provider error) but the provider's typed ``error_type``."""
    llm, usage = WireLLM(timeout_wire(code=None), timeout_wire(code=None, gen="gen-2"), ok_wire()), {}
    assert round_call(llm, wire_env, usage)[0] is None and len(llm.sent) == 2 and len(attempts(wire_env)) == 2
    assert [row["error_kind"] for row in events(wire_env, "llm_api_error")] == ["provider_error", "provider_error"]
    assert provider_no_call_source(usage, False) == ("timeout_repeat_spent_no_resend", True)
    llm, usage = WireLLM(timeout_wire(code=None), ok_wire()), {}  # Main keeps a stream rejection's no-repeat policy
    assert round_call(llm, wire_env, usage, child=False)[0] is None and len(llm.sent) == 1
    assert TIMEOUT_REPEAT_KEY not in usage and provider_no_call_source(usage, False) == ("", False)


def test_a_timeout_on_the_last_ordinary_attempt_still_hands_over_without_a_call(wire_env, sleeps):
    llm, usage = WireLLM(*[Wire(error_frame(502, None)) for _ in range(5)], timeout_wire(), ok_wire()), {}
    assert round_call(llm, wire_env, usage)[0] is None and len(llm.sent) == 6
    assert usage[TIMEOUT_REPEAT_KEY]["budget_spent"] is True
    assert usage[call_mod.RETRY_ATTEMPTS_SPENT_KEY] is True  # six real attempts: an honest series
    assert provider_no_call_source(usage, True)[0] == "timeout_repeat_spent_no_resend"


@pytest.mark.parametrize("name", sorted(OUTPUT))
def test_timeout_after_any_model_output_then_timeout_sends_twice_and_hands_over(wire_env, sleeps, name):
    llm, usage = WireLLM(timeout_wire(*OUTPUT[name]), timeout_wire(*OUTPUT[name], gen="gen-2"), ok_wire()), {}
    assert round_call(llm, wire_env, usage) == (None, 0.0)
    assert len(llm.sent) == 2 and len(attempts(wire_env)) == 2
    assert provider_no_call_source(usage, False) == ("timeout_repeat_spent_no_resend", True)
    assert provider_no_call_source(usage, True)[0] == "timeout_repeat_spent_no_resend"  # no deadline grace call
    assert usage.get(call_mod.RETRY_ATTEMPTS_SPENT_KEY) is not True  # two attempts claim no spent series


@pytest.mark.parametrize("second", ["pre_output_502", "unknown_eof", "bad_request"])
def test_a_failed_repeat_keeps_its_own_class_and_never_sends_a_third_time(wire_env, sleeps, second):
    repeat = {
        "pre_output_502": Wire(error_frame(502, None)),
        "role_only_504": Wire(*NO_OUTPUT["role_only"], error_frame(504, None)),
        "unknown_eof": Wire(*OUTPUT["content"]),  # the wire ends without terminal framing
        "bad_request": Wire(*OUTPUT["content"], error_frame(400, None)),
    }[second]
    llm, usage = WireLLM(timeout_wire(), repeat, ok_wire(), ok_wire()), {}
    assert round_call(llm, wire_env, usage)[0] is None and len(llm.sent) == 2
    kind = usage["_last_llm_error_kind"]
    assert kind == {"pre_output_502": "provider_transient", "role_only_504": "provider_transient",
                    "unknown_eof": "provider_outcome_unknown", "bad_request": "bad_request"}[second]
    source = provider_no_call_source(usage, False)[0]
    assert source == ("provider_outcome_unknown_no_resend" if second == "unknown_eof" else "timeout_repeat_spent_no_resend")


@pytest.mark.parametrize("name", ["nothing", "usage_only", "name_only_tool_start"])
def test_a_timeout_before_model_output_keeps_the_ordinary_transient_budget(wire_env, sleeps, name):
    """Six real sends each; every other pre-output shape is pinned by the decoder test above."""
    llm, usage = WireLLM(*[Wire(*NO_OUTPUT[name], error_frame()) for _ in range(6)]), {}
    assert round_call(llm, wire_env, usage)[0] is None
    assert len(llm.sent) == 6 and TIMEOUT_REPEAT_KEY not in usage
    assert provider_no_call_source(usage, False)[0] == "retry_wall_exhausted_no_repay"


@pytest.mark.parametrize("case", ["untyped_503_after_output", "main_route", "unknown_eof_first"])
def test_other_failures_and_other_actors_keep_their_existing_policy(wire_env, sleeps, case):
    if case == "untyped_503_after_output":  # a 5xx without a typed timeout stays an ordinary transient
        wires, child, sends = [Wire(*OUTPUT["content"], error_frame(503, None)) for _ in range(6)], True, 6
    elif case == "pre_output_502":
        wires, child, sends = [Wire(error_frame(502, None)) for _ in range(6)], True, 6
    elif case == "main_route":  # Main (and every non-API actor) keeps its six same-model attempts
        wires, child, sends = [timeout_wire() for _ in range(6)], False, 6
    else:  # an initial unknown outcome is never repeated as the same request
        wires, child, sends = [Wire(*OUTPUT["content"])], True, 1
    llm, usage = WireLLM(*wires), {}
    assert round_call(llm, wire_env, usage, child=child)[0] is None
    assert len(llm.sent) == sends and TIMEOUT_REPEAT_KEY not in usage


def test_the_deadline_can_refuse_the_repeat_and_still_hands_over(wire_env):
    """The real backoff gate: a deadline that cannot absorb 4 s plus the retry floor sends nothing more."""
    llm, usage = WireLLM(timeout_wire(), ok_wire()), {}
    assert round_call(llm, wire_env, usage, deadline_ts=time.time() + 6)[0] is None
    assert len(llm.sent) == 1 and usage[TIMEOUT_REPEAT_KEY]["first"]["explicit_timeout"] is True
    assert provider_no_call_source(usage, True)[0] == "timeout_repeat_spent_no_resend"
    assert [row["error_kind"] for row in events(wire_env, "llm_retry_deadline_exhausted")] == ["provider_transient"]


def test_a_budget_refusal_of_the_repeat_propagates_to_the_budget_rail(wire_env, sleeps, monkeypatch):
    """An unresolved bound is exposure, not spend (#1487): another task's known charge fills the wallet."""
    monkeypatch.setenv("TOTAL_BUDGET", "1.5")

    def known_spend_lands():
        ua.record_subscription_session("other-session", drive_root=wire_env, route="subscription",
                                       task_id="other", root_task_id="other", spend_usd=1.5)

    llm = WireLLM(Wire(*OUTPUT["reasoning"], error_frame(), on_read=known_spend_lands), ok_wire())
    with pytest.raises(ua.BudgetExceeded):
        round_call(llm, wire_env, {})
    assert len(llm.sent) == 1 and [row["task_id"] for row in attempts(wire_env)].count(CHILD) == 1


def test_only_a_usable_response_resets_the_allowance_for_a_later_round(wire_env, sleeps):
    llm, usage = WireLLM(timeout_wire(), ok_wire("first"), timeout_wire(gen="gen-3"), ok_wire("second")), {}
    assert round_call(llm, wire_env, usage, round_idx=1)[0]["content"] == "first"
    assert round_call(llm, wire_env, usage, round_idx=2)[0]["content"] == "second"
    assert len(llm.sent) == 4 and TIMEOUT_REPEAT_KEY not in usage
    stale = {TIMEOUT_REPEAT_KEY: {"round_id": "other-execution:round:9", "first": {}}}
    llm, usage = WireLLM(timeout_wire(gen="gen-5"), ok_wire("third")), {**stale, "execution_id": "e"}
    assert round_call(llm, wire_env, usage, round_idx=3)[0]["content"] == "third" and len(llm.sent) == 2


# ---------------------------------------------------------------- the child loop and its parent


def child_drive(root):
    """The child's own execution drive in the host layout (``task_custody.own_child_drives``)."""
    drive = root / "task_drives" / CHILD
    (drive / "logs").mkdir(parents=True, exist_ok=True)
    return drive


def child_loop(root, llm, *, route_kind="api_model", exact=True, prior=None, prefix=(), on_note=None):
    drive = child_drive(root)
    registry = ToolRegistry(repo_dir=root, drive_root=drive)
    registry._ctx.exact_model_route = exact
    registry._ctx._configured_subagent_route_kind = route_kind  # set by subagent_bootstrap for a configured row
    registry._ctx.task_model_override = MODEL
    notes = []
    messages = [*prefix, {"role": "user", "content": "Research the question and report."}, *(prior or [])]

    def emit(text, **_kw):
        notes.append(text)
        if on_note is not None:
            on_note(text)

    result = run_llm_loop(messages=messages, tools=registry, llm=llm, drive_logs=drive / "logs",
                          emit_progress=emit, incoming_messages=queue.Queue(),
                          task_type="task", task_id=CHILD, drive_root=drive)
    return (*result, notes)


def parent_tools(root):
    from ouroboros.task_results import write_task_result

    write_task_result(root, PARENT, "running", root_task_id=PARENT)  # the lineage query_data checks
    tools = ToolRegistry(root / "parent-repo", root / "parent-execution")
    tools._ctx.task_id = PARENT
    tools._ctx.task_metadata = {"budget_drive_root": str(root), "root_task_id": PARENT}
    return tools


def parent_reads_error_rows(root):
    """The notice's own locator, through the parent's real ``query_data`` tool."""
    result = parent_tools(root).execute_result("query_data", {
        "op": "jsonl", "kind": "events_log", "child_task_id": CHILD,
        "filter": {"field": "type", "op": "eq", "value": "llm_api_error"}})
    assert result.status == "ok", result.text
    return json.loads(result.text)["data"]


def deliver_to_parent(root, monkeypatch, text, usage, trace):
    """The real child terminal: ``emit_task_results`` stores the row the parent's readers project."""
    from ouroboros import agent_task_pipeline as pipeline

    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *_a, **_kw: None)
    task = {"id": CHILD, "type": "task", "chat_id": 1, "text": "Research the question and report.",
            "parent_task_id": PARENT, "root_task_id": PARENT, "delegation_role": "subagent"}
    pipeline.emit_task_results(SimpleNamespace(drive_root=root, repo_dir=root), None, None, [], task, text, usage,
                               trace, start_time=0.0, drive_logs=root / "logs")


def parent_views(root):
    from ouroboros.tools.control_task_results import _get_task_result, _wait_for_task
    from tests.test_child_result_disposition import _parent_ctx

    parent = _parent_ctx(root, PARENT)
    batch = parent_tools(root).execute_result("wait_tasks", {"task_ids": [CHILD], "timeout_sec": 0, "mode": "all_terminal"})
    assert batch.status == "ok"
    return _get_task_result(parent, CHILD), _wait_for_task(parent, CHILD, timeout_sec=0), json.loads(batch.text)["tasks"][CHILD]


def test_child_hands_its_parent_the_decision_with_saved_work_and_no_tool_or_summary_call(wire_env, sleeps, monkeypatch):
    """Timeout after partial tool arguments, then the repeat times out: two sends, no tool, no forced final."""
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.task_status import load_effective_task_result
    from ouroboros.tools.join_ledger import _child_result_sha256

    (task_artifact_dir_path(wire_env, CHILD, create=True) / "notes.md").write_text("earlier deliverable\n")
    prior = [{"role": "assistant", "content": "Draft finding: source A disagrees with B."},
             {"role": "user", "content": "Continue."}]
    llm = WireLLM(timeout_wire(*OUTPUT["tool_arguments"], gen="gen-a"), timeout_wire(*OUTPUT["tool_arguments"], gen="gen-b"))
    text, usage, trace, _notes = child_loop(wire_env, llm, prior=prior)

    assert len(llm.sent) == 2 and trace["tool_calls"] == [] and not (wire_env / "rep").exists()
    assert trace["forced_finalization"]["source"] == "timeout_repeat_spent_no_resend"
    assert text == "Draft finding: source A disagrees with B."  # saved work, never the partial stream
    assert (usage["execution_status"], usage["reason_code"]) == ("infra_failed", "provider_unavailable")
    assert usage["terminal_provider_cause"] == "server_timeout"
    ids = [row["attempt_id"] for row in attempts(wire_env)]
    notice = usage["terminal_host_notice"]
    assert len(ids) == 2 and [row["state"] for row in attempts(wire_env)] == ["unresolved", "unresolved"]  # cost kept unknown
    assert "explicit timeout (status 504)" in notice and "It was repeated once" in notice
    assert "failed as provider_transient" in notice and "not adopted as an answer" in notice
    assert all(attempt_id in notice for attempt_id in ids) and "gen-a" in notice and "gen-b" in notice
    assert f'ids=["{CHILD}"]' in notice and "The parent task decides what follows." in notice
    assert "write_file" not in notice and '"path"' not in notice  # never the partial tool call

    deliver_to_parent(wire_env, monkeypatch, text, usage, trace)
    full, waited, compact = parent_views(wire_env)
    for view in (full, waited):
        assert "Draft finding: source A disagrees with B." in view and view.endswith("[Host status]\n" + notice)
        assert '"reason_code": "provider_unavailable"' in view and "notes.md" in view
    assert compact["terminal_host_notice"] == notice and compact["status"] == "failed"
    rows = parent_reads_error_rows(wire_env)  # the notice's locator opens the attempts' own typed rows
    assert [row["physical_attempt_id"] for row in rows] == ids and [row["generation_id"] for row in rows] == ["gen-a", "gen-b"]
    assert all(row["explicit_timeout"] and row["model_output_received"] for row in rows)
    stored = load_effective_task_result(wire_env, CHILD)
    assert compact["child_result_sha256"] == _child_result_sha256(stored)
    # The failure facts are part of the result identity; late money is not.
    assert _child_result_sha256({**stored, "terminal_host_notice": ""}) != _child_result_sha256(stored)
    assert _child_result_sha256({**stored, "accounted_upper_bound_usd": 9.0, "cost_final": True}) == _child_result_sha256(stored)


def test_new_child_without_saved_work_fails_with_host_words_and_the_typed_notice(wire_env, sleeps, monkeypatch):
    llm = WireLLM(timeout_wire(*OUTPUT["content"]), Wire(*OUTPUT["content"]))  # timeout, then an unknown repeat
    text, usage, trace, _notes = child_loop(wire_env, llm)
    assert len(llm.sent) == 2 and trace["forced_finalization"]["source"] == "provider_outcome_unknown_no_resend"
    assert "Partial finding" not in text and usage["terminal_origin"] == "host_notice"
    assert usage["terminal_provider_cause"] == "provider_outcome_unknown"  # the repeat, not the first timeout
    notice = usage["terminal_host_notice"]
    assert "the repeat has no confirmed provider outcome" in notice and "failed as" not in notice
    assert events(child_drive(wire_env), "network_wait") == []  # no wait episode, no new generation after it
    deliver_to_parent(wire_env, monkeypatch, text, usage, trace)
    full, _waited, compact = parent_views(wire_env)
    assert compact["status"] == "failed" and compact["terminal_host_notice"] == notice and notice in full


@pytest.mark.parametrize("repeat,said", [
    (refused_connect(), "was not sent (transport_unavailable)"),  # released before dispatch: never reads as sent
    (timeout_wire(code=None, gen="gen-2"), "It was repeated once"),  # a code-less typed timeout, end to end
])
def test_the_notice_reads_the_repeats_physical_receipt_and_no_summary_is_bought(wire_env, sleeps, repeat, said):
    first = timeout_wire(code=None) if isinstance(repeat, Wire) else timeout_wire()
    llm = WireLLM(first, repeat, ok_wire("a third generation"))
    text, usage, trace, _notes = child_loop(wire_env, llm)
    assert len(llm.sent) == 2 and "a third generation" not in text and trace["tool_calls"] == []
    assert trace["forced_finalization"]["source"] == "timeout_repeat_spent_no_resend"
    notice = usage["terminal_host_notice"]
    assert said in notice and ("typed as a timeout" in notice) is isinstance(repeat, Wire)
    states = [row["state"] for row in attempts(wire_env)]
    assert states[0] == "unresolved" and states[-1] == ("unresolved" if isinstance(repeat, Wire) else "released")


def test_child_whose_repeat_answers_continues_normally(wire_env, sleeps):
    text, usage, trace, _notes = child_loop(wire_env, WireLLM(timeout_wire(), ok_wire("Final report.")))
    assert text == "Final report." and "terminal_host_notice" not in usage and TIMEOUT_REPEAT_KEY not in usage
    assert usage.get("reason_code") is None and "forced_finalization" not in trace


def _timed_wire(monkeypatch, llm, *, interrupt=None):
    from ouroboros import loop_transport

    sent_at = []
    elapsed, epoch = 0.0, time.time()
    monkeypatch.setattr(loop_transport, "time", SimpleNamespace(monotonic=lambda: elapsed, time=lambda: epoch + elapsed))

    def sleep(sec, wake):
        nonlocal elapsed
        if interrupt is not None and interrupt():
            assert wake()
            return True
        elapsed += sec
        assert elapsed <= 10_000, "the scripted provider has already recovered or refused"
        return False

    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", sleep)
    create = llm._endpoint.chat.completions.create

    def create_at_clock(**kwargs):
        sent_at.append(elapsed)
        return create(**kwargs)

    monkeypatch.setattr(llm._endpoint.chat.completions, "create", create_at_clock)
    return sent_at


@pytest.mark.parametrize("count, last_status, cause, paid_loss", [
    pytest.param(13, None, "", False, id="long-outage-recovers"),
    pytest.param(5, 400, "bad_request", False, id="received-refusal-400-no-recap"),
    pytest.param(5, 402, "quota_exhausted", False, id="received-refusal-402-no-recap"),
    pytest.param(6, None, "", True, id="price-yet-no-answer-advances-backoff"),
])
def test_reachable_endpoint_paces_an_exact_child_after_eof(wire_env, monkeypatch, count, last_status, cause, paid_loss):
    """HEAD 405 proves reachability, not a usable answer; a usage frame can settle price alone."""
    import httpx
    from openai import APIStatusError

    heads, notices = [], []
    monkeypatch.setattr(httpx.Client, "head", lambda self, url, **kw: heads.append(url) or httpx.Response(405))
    refusal_text = "Fixture provider declined this generation."
    if last_status is None:
        terminal_wire = ok_wire()
    else:
        refusal = {"error": {"message": refusal_text}}
        response = httpx.Response(last_status, json=refusal, request=httpx.Request("POST", "https://fixture.invalid/v1/chat/completions"))
        terminal_wire = APIStatusError(refusal_text, response=response, body=refusal)
    losses = [Wire(call_start('{"path":"lost","content":"partial"}')) for _ in range(count)]
    if paid_loss:
        losses[0] = Wire(chunk(usage={"prompt_tokens": 10, "completion_tokens": 0, "cost": 0.25}, gen="gen-paid"),
                         read_error=httpx.ReadError("fixture stream broke after its usage frame"))
    llm = WireLLM(*losses, terminal_wire, ok_wire("Unwanted recap."))
    sent_at = _timed_wire(monkeypatch, llm)
    text, usage, trace, notes = child_loop(wire_env, llm, on_note=lambda line: notices.append((len(sent_at), line)))
    rows = attempts(wire_env)
    assert len(llm.sent) == len(rows) == count + 1 and len(heads) == count
    assert sent_at[0] == 0
    assert [later - earlier for earlier, later in zip(sent_at, sent_at[1:])] == pytest.approx(
        [4, 8, 16, 32, 60, 120, 240, 480, 960, 1800, 1800, 1800, 1800][:count])
    assert [row["state"] for row in rows[:-1]] == ["settled"] * paid_loss + ["unresolved"] * (count - paid_loss)
    assert len({row["attempt_id"] for row in rows}) == count + 1
    assert all(row.get("cost_usd") is None and not row.get("cost_final") for row in rows[paid_loss:-1])
    if paid_loss:
        assert rows[0]["cost_usd"] == 0.25 and rows[0]["cost_final"] is True
    errors = [row for row in events(child_drive(wire_env), "llm_api_error") if row["error_kind"] == "provider_outcome_unknown"]
    assert [row["physical_attempt_id"] for row in errors] == [row["attempt_id"] for row in rows[:-1]]
    assert len({row["round_id"] for row in errors}) == 1 and {row["model"] for row in errors} == {MODEL}
    assert all(row["stream_incomplete"] and not row["retry_same_request"] for row in errors)
    assert [row.get("model_output_received") for row in errors] == [None] * paid_loss + [True] * (count - paid_loss)
    assert trace["tool_calls"] == [] and not (wire_env / "lost").exists()
    assert any("1 lost answer" in line and "cost" in line.lower() and "unknown" in line.lower() for line in notes)
    if last_status is None:
        if not paid_loss:
            assert [sum(start <= t < start + 3600 for t in sent_at) for start in (0, 3600, 7200)] == [10, 2, 2]
        assert text == "Recovered answer." and rows[-1]["state"] == "settled"
        assert rows[-1]["cost_usd"] == 0.01 and rows[-1]["cost_final"] is True
        assert not usage.get("reason_code") and "forced_finalization" not in trace
        final_notice = next((line for sent, line in notices if sent == count + 1 and f"{count} lost answers" in line), "")
    else:
        assert events(child_drive(wire_env), "llm_api_error")[-1]["status_code"] == last_status
        assert "forced_finalization" in trace and "Unwanted recap." not in text
        assert usage["terminal_provider_cause"] == cause
        assert usage["execution_status"] == "infra_failed"
        final_notice = usage["terminal_provider_notice"]
        assert refusal_text in final_notice
        deliver_to_parent(wire_env, monkeypatch, text, usage, trace)
        assert parent_views(wire_env)[2]["status"] == "failed"
    assert f"{count} lost answers" in final_notice
    assert "cost" in final_notice.lower() and "unknown" in final_notice.lower()
    assert not re.search(r"\$0(?:\.0+)?(?![.\d])", final_notice)


def test_paid_usage_only_loss_and_spare_denial_end_without_another_send(wire_env, monkeypatch):
    """A settled bill for an incomplete stream does not clear the unknown outcome ahead of a typed denial."""
    import httpx

    from ouroboros import llm_claudexor, loop, loop_transport
    from tests._native_model_testing import B, Gateway, ROUTE, SIBLING, _DENIED, _bounded_creates

    saved_settings(monkeypatch, wire_env, OUROBOROS_MODEL_FALLBACKS=f"{SIBLING},vendor/unused")
    monkeypatch.setattr(loop, "_rebind_context_fit_plan", lambda plan, *_a, **_kw: (plan, "max"))
    denied, state = _DENIED
    gateway = Gateway([dict(denied, route={**ROUTE, "model": B})], [state])
    monkeypatch.setattr(llm_claudexor, "ensure_owned_gateway", lambda **_kw: gateway)
    _bounded_creates(monkeypatch, gateway, 1)
    loss = Wire(chunk(usage={"prompt_tokens": 10, "completion_tokens": 0, "cost": 0.25}, gen="gen-paid"),
                read_error=httpx.ReadError("fixture stream broke after its usage frame"))
    llm = WireLLM(loss, ok_wire("Unexpected after denial."))
    monkeypatch.setattr(llm, "claudexor_model_catalog", lambda source, account=None, *, requested_model="", **_kw:
                        {"source": source, "models": [{"id": requested_model}]})
    probes = []
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable",
                        lambda _client, model, **_kw: probes.append(model) or {})
    sent_at = _timed_wire(monkeypatch, llm)

    text, usage, trace, _notes = child_loop(wire_env, llm, exact=False)

    assert sent_at == [0] and [model["model"] for model in llm.sent] == [MODEL] and probes == [MODEL]
    assert [payload["model"] for payload, _key in gateway.uploads] == [B] and len(gateway.creates) == 1
    paid, _denied = attempts(wire_env)
    assert paid["state"] == "settled" and paid["cost_usd"] == 0.25 and paid["cost_final"] is True
    assert trace["forced_finalization"]["source"] == "provider_outcome_unknown_no_resend"
    notice = text + "\n" + usage.get("terminal_provider_notice", "")
    assert "1 lost answer" in notice and "unreported cost" in notice


@pytest.mark.parametrize("case", ["exact-child", "mixed-fallback", "final-redial"])
def test_released_repair_does_not_hide_the_original_sent_call(wire_env, monkeypatch, case):
    from ouroboros import loop, loop_transport, owner_mailbox

    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", lambda *a, **kw: {"kind": "upstream_http"})

    def rejected():
        error = RuntimeError("unsupported session_id")
        error.status_code = 400
        return error

    if case == "final-redial":
        monkeypatch.setattr(loop_transport, "_episode_remaining_window", lambda *a: (5.0 - loop_transport.time.monotonic(), False))
        first = []
    elif case == "mixed-fallback":
        saved_settings(monkeypatch, wire_env, OUROBOROS_MODEL_FALLBACKS="vendor/spare")
        monkeypatch.setattr(loop, "_rebind_context_fit_plan", lambda plan, *_a, **_kw: (plan, "max"))
        refusal = RuntimeError("primary refusal")
        refusal.status_code = 400
        first = [refusal]
    else:
        first = [rejected(), refused_connect()]
    terminal = case != "exact-child"
    llm = WireLLM(Wire(*OUTPUT["content"]), *first, rejected(), refused_connect(),
                  ok_wire("Unexpected recap." if terminal else "Recovered answer."))

    def stop_mixed_wait():
        if case != "mixed-fallback" or len(llm.sent) < 4:
            return False
        return owner_mailbox.write_owner_message(child_drive(wire_env), "budget ceiling reached", CHILD,
                                                  msg_id="stop-mixed-wait", kind=owner_mailbox.KIND_FINALIZE_NOW)

    _timed_wire(monkeypatch, llm, interrupt=stop_mixed_wait)
    text, usage, trace, notes = child_loop(wire_env, llm, exact=case != "mixed-fallback",
        prefix=[{"role": "system", "content": "Stable prefix"}])
    assert [len(row["ledger_attempt_ids"]) for row in usage["llm_call_refs"]] == [
        1, *([len(first)] if first else []), 2, *([] if terminal else [1])]
    repair_posts = llm.sent[-2:] if terminal else llm.sent[-3:-1]
    assert ["session_id" in post["extra_body"] for post in repair_posts] == [True, False]
    if case == "mixed-fallback":
        assert llm.sent[-1]["model"] == "vendor/spare"
        assert not any("vendor/spare was not sent" in note for note in notes)
    if case == "final-redial":
        assert events(child_drive(wire_env), "network_wait")[-1]["detail"] == "deadline_after_final_redial"
    assert not any("redialing automatically" in note for note in notes)
    rows = attempts(wire_env)
    assert rows[0]["state"] == "unresolved" and rows[0].get("cost_usd") is None and not rows[0].get("cost_final")
    if terminal:
        assert text != "Unexpected recap." and usage["terminal_provider_cause"] == "provider_outcome_unknown"
        assert usage["_pending_transport_outcome"]["physical_attempt_id"] == rows[0]["attempt_id"]
        assert trace["forced_finalization"]["source"] == "provider_outcome_unknown_no_resend"
    else:
        assert text == "Recovered answer." and rows[-1]["state"] == "settled"
        assert rows[-1]["cost_usd"] == 0.01 and rows[-1]["cost_final"] is True
        assert "forced_finalization" not in trace and not any("2 lost answers" in note for note in notes)


def test_dispatch_window_closes_after_probe_without_buying_a_deadline_recap(wire_env, monkeypatch):
    from ouroboros import loop_transport

    def reachable(*a, **kw):
        # The reserved part of the window remains available for an ordinary summary.
        monkeypatch.setattr(call_mod, "owner_deadline_exhausted", lambda **kw: kw["reserve_sec"] > 0)
        return {"kind": "upstream_http"}

    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", reachable)
    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", lambda *a: False)
    llm = WireLLM(Wire(*OUTPUT["content"]), ok_wire("unwanted recap"))
    _text, usage, trace, _ = child_loop(wire_env, llm)
    assert len(llm.sent) == 1
    assert events(child_drive(wire_env), "network_wait")[-1]["detail"] == "deadline_refused_dispatch"
    assert usage["_pending_transport_outcome"]["physical_attempt_id"] == attempts(wire_env)[0]["attempt_id"]
    assert trace["forced_finalization"]["source"] == "provider_outcome_unknown_no_resend"


def test_child_continues_after_eof_without_replaying_a_completed_tool(wire_env, monkeypatch):
    from ouroboros import loop_transport

    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", lambda *a, **kw: {"kind": "upstream_http"})
    tool = chunk({"tool_calls": [{"index": 0, "id": "done", "type": "function",
                                  "function": {"name": "list_files", "arguments": "{}"}}]})
    llm = WireLLM(Wire(*OUTPUT["content"]), Wire(*OUTPUT["content"]), Wire(tool, chunk({}, finish="tool_calls"), DONE),
                  Wire(*OUTPUT["tool_arguments"]), refused_connect(), Wire(*OUTPUT["content"]), ok_wire())
    sent_at = _timed_wire(monkeypatch, llm)
    text, usage, trace, notes = child_loop(wire_env, llm)
    assert text == "Recovered answer." and not usage.get("reason_code")
    assert [(row["tool"], row["status"]) for row in trace["tool_calls"]] == [("list_files", "ok")]
    assert [row.get("tool_call_id") for row in llm.sent[-1]["messages"] if row["role"] == "tool"] == ["done"]
    assert [row["state"] for row in attempts(wire_env)] == [
        "unresolved", "unresolved", "settled", "unresolved", "released", "unresolved", "settled"]
    # The tool reply resets both clocks. The released connect advances only the
    # episode's backoff; the next EOF adds one loss and advances the backoff again.
    assert sent_at[:3] == pytest.approx([0, 4, 12])
    first_loss, released, second_loss, answered = sent_at[3:]
    assert [released - first_loss, second_loss - released, answered - second_loss] == pytest.approx([4, 8, 16])
    lost = [row for row in events(child_drive(wire_env), "llm_api_error") if row["error_kind"] == "provider_outcome_unknown"]
    first, second, third, fourth = [row["round_id"] for row in lost]
    assert first == second and third == fourth and first != third
    counts = re.findall(r"\b(\d+) lost answers?\b", "\n".join(notes))
    assert set(counts) == {"1", "2"} and counts[-1] == "2"


@pytest.mark.parametrize("route_kind,exact", [("agent_session", True), ("", False)], ids=["session_nanny", "main"])
def test_nanny_and_main_rounds_keep_the_six_attempt_burst(wire_env, sleeps, route_kind, exact):
    llm = WireLLM(*[timeout_wire() for _ in range(6)])
    _text, usage, trace, _notes = child_loop(wire_env, llm, route_kind=route_kind, exact=exact)
    assert len(llm.sent) == 6 and TIMEOUT_REPEAT_KEY not in usage and "terminal_host_notice" not in usage
    assert trace["forced_finalization"]["source"] == "retry_wall_exhausted_no_repay"
