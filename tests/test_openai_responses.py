"""Direct OpenAI Responses: the connection-selected API under the shared client.

Home of ``ouroboros/openai_responses.py`` and ``ouroboros/openai_responses_custody.py``: the request projection,
the reply reading and its usability facts, exact item custody and replay, the stream assembler, and the
public ``LLMClient.chat`` call sites that send through them.
"""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest

import ouroboros.llm_fallback as llm_fallback
from ouroboros._usage_response import UnusableReplyError, finish_reason_field, reply_usability, usage_reply_usability
from ouroboros.anthropic_native_custody import (
    context_custody_proxy,
    observability_custody_projection,
    physical_custody_projection,
    public_custody_projection,
    scrub_native_custody,
)
from ouroboros.llm import LLMClient
from ouroboros.llm_stream import IncompleteProviderStream, ProviderStreamError, ResponsesAccumulator
from ouroboros.openai_responses import (
    ResponsesProjectionError,
    completion_view,
    input_items,
    responses_payload,
)
from ouroboros.openai_responses_custody import (
    REPLAYED_TARGET_KEY,
    RESPONSES_CONSUMED_KEY,
    RESPONSES_RECEIPT_KEY,
    responses_tool_unit_active,
    visible_text,
)
from ouroboros.request_wire_contract import canonical_sha256
from ouroboros.usage_accounting import PhysicalAttemptCapture
from tests._api_provider_testing import transport as transport

MODEL = "gpt-6.1-terra"


def _target(**overrides):
    return {"provider": "openai", "resolved_model": MODEL, "usage_model": f"openai/{MODEL}",
            "base_url": "https://api.openai.com/v1", "default_headers": {}, "api_surface": "responses",
            "connection": "", "supports_openrouter_extensions": False, "supports_generation_cost": False,
            **overrides}


def _tool(name="read_file", **function):
    return {"type": "function", "function": {"name": name, "description": "Read one file.",
                                             "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                                             **function}}


def _message(text, phase=None, status="completed", ident="msg_1"):
    item = {"id": ident, "type": "message", "role": "assistant", "status": status,
            "content": [{"type": "output_text", "text": text, "annotations": []}]}
    return {**item, **({"phase": phase} if phase else {})}


def _call(call_id="call_1", name="read_file", arguments='{"path":"a"}', status="completed"):
    return {"id": f"fc_{call_id}", "type": "function_call", "call_id": call_id, "name": name,
            "arguments": arguments, "status": status}


REASONING = {"id": "rs_1", "type": "reasoning", "summary": [], "encrypted_content": "OPAQUE-ENCRYPTED"}
REFUSAL = {"id": "msg_r", "type": "message", "role": "assistant", "status": "completed",
           "content": [{"type": "refusal", "refusal": "I can't help with that request."}]}
USAGE = {"input_tokens": 1000, "input_tokens_details": {"cached_tokens": 600, "cache_write_tokens": 0},
         "output_tokens": 50, "output_tokens_details": {"reasoning_tokens": 30}, "total_tokens": 1050}


def _body(*items, status="completed", reason=None, usage=USAGE, **extra):
    body = {"id": "resp_1", "object": "response", "status": status, "model": MODEL, "output": list(items),
            "usage": copy.deepcopy(usage) if usage is not None else None, **extra}
    if status == "incomplete":
        body["incomplete_details"] = {"reason": reason} if reason else {}
    return body


class _Response:
    def __init__(self, payload):
        self.payload = payload

    def model_dump(self):
        return copy.deepcopy(self.payload)


def _install(monkeypatch, client, replies, target=None):
    """The real chat path with the provider's ``responses.create`` and the attempt executor stubbed."""
    captured, queue, holder = [], list(replies), {"capture": None}

    def create(**kwargs):
        captured.append(copy.deepcopy(kwargs))
        item = queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        return _Response(item)

    remote = SimpleNamespace(responses=SimpleNamespace(create=create),
                             chat=SimpleNamespace(completions=SimpleNamespace(create=None)))
    monkeypatch.setattr(client, "_resolve_remote_target", lambda _model: dict(target or _target()))
    monkeypatch.setattr(client, "_get_remote_client", lambda _target: remote)
    monkeypatch.setattr(client, "_make_no_proxy_client", lambda *_a, **_k: (remote, SimpleNamespace(close=lambda: None)))

    def execute(request, send, before_dispatch=None):
        response = send()
        attempt_id = f"attempt-{len(captured)}"
        holder["capture"] = PhysicalAttemptCapture(
            attempt_id=attempt_id, model=request.model, provider=request.provider, state="settled",
            candidate_measurement_kind="canonical_json_v1", candidate_raw_sha256=request.candidate_raw_sha256,
            candidate_manifest_ref={"path": f"physical/{attempt_id}.json", "call_id": attempt_id,
                                    "sha256": canonical_sha256(attempt_id)})
        return response

    monkeypatch.setattr(llm_fallback, "_execute_candidate", execute)
    monkeypatch.setattr(llm_fallback, "last_physical_attempt_capture", lambda: holder["capture"])
    return captured


# --- request projection --------------------------------------------------------------------------------

def test_payload_projects_roles_media_tools_and_options_without_inventing_any():
    messages = [
        {"role": "system", "content": "Governance.", "_host_context_kind": "stable"},
        {"role": "user", "content": [{"type": "text", "text": "look", "cache_control": {"type": "ephemeral"}},
                                     {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA",
                                                                         "detail": "high"}}]},
        {"role": "assistant", "content": "Reading.", "reasoning_details": [{"type": "reasoning.encrypted"}],
         "tool_calls": [{"id": "x" * 80, "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "x" * 80, "content": [{"type": "text", "text": "body"},
                                                               {"type": "image", "source": {"type": "base64",
                                                                "media_type": "image/jpeg", "data": "QQ=="}}]},
        {"role": "user", "content": "clock line"},
    ]
    payload = responses_payload(_target(), messages, effort="xhigh", max_tokens=4096, tool_choice={
        "type": "function", "function": {"name": "read_file"}}, temperature=None,
        tools=[_tool(), _tool("strict_one", strict=True)], response_format={
            "type": "json_schema", "json_schema": {"name": "verdict", "schema": {"type": "object"}, "strict": True}},
        cache_identity="ouroboros-key", stream=True)
    system, user, assistant, call, output, clock = payload["input"]
    assert system == {"role": "system", "content": "Governance."}
    assert user["content"] == [{"type": "input_text", "text": "look"},
                               {"type": "input_image", "image_url": "data:image/png;base64,AAAA", "detail": "high"}]
    assert assistant == {"role": "assistant", "content": "Reading."}  # no phase or item id is invented
    assert call["type"] == "function_call" and call["call_id"] == output["call_id"] and len(call["call_id"]) <= 64
    assert output["output"][1] == {"type": "input_image", "image_url": "data:image/jpeg;base64,QQ=="}
    assert clock == {"role": "user", "content": "clock line"}  # host rows keep their role
    assert [tool["strict"] for tool in payload["tools"]] == [False, True]  # omitted is false, authored stays
    assert payload["tool_choice"] == {"type": "function", "name": "read_file"}
    assert payload["text"] == {"format": {"type": "json_schema", "name": "verdict", "schema": {"type": "object"},
                                          "strict": True}}
    assert (payload["store"], payload["max_output_tokens"], payload["reasoning"], payload["stream"],
            payload["prompt_cache_key"]) == (False, 4096, {"effort": "xhigh"}, True, "ouroboros-key")
    assert "previous_response_id" not in payload and "stream_options" not in payload
    assert "reasoning_details" not in json.dumps(payload)


def test_an_input_branch_without_a_responses_form_is_refused_never_dropped():
    with pytest.raises(ResponsesProjectionError):
        input_items(_target(), [{"role": "user", "content": [{"type": "input_audio", "data": "..."}]}])
    with pytest.raises(ResponsesProjectionError):
        input_items(_target(), [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}])


# --- reply reading and usability -----------------------------------------------------------------------

def _normalize(body, target=None):
    return LLMClient(api_key="k")._normalize_remote_response(body, target or _target(), skip_cost_fetch=True)


def test_completed_call_reply_keeps_exact_usage_and_unknown_cost_unknown():
    message, usage = _normalize(_body(REASONING, _message("Reading.", "commentary"), _call()))
    assert message["content"] == "Reading."
    assert message["tool_calls"] == [{"id": "call_1", "type": "function",
                                      "function": {"name": "read_file", "arguments": '{"path":"a"}'}}]
    assert (usage["prompt_tokens"], usage["completion_tokens"], usage["cached_tokens"]) == (1000, 50, 600)
    assert usage["output_tokens_details"] == {"reasoning_tokens": 30}  # output already includes reasoning
    assert "cache_write_tokens" not in usage  # the wire's nested zero stays in details
    assert usage["response_finish_reason"] == "tool_calls" and usage["response_status"] == "completed"
    assert finish_reason_field(usage, message) == {}  # the call is real, a provider finish label was not reported
    assert usage["cost"] is None and usage["cost_final"] is False  # no tariff offline: unknown, never zero
    assert usage_reply_usability(usage, message) == "usable"


@pytest.mark.parametrize("field", ["cache_write_tokens", "cache_creation_tokens", "cache_creation_input_tokens", None])
def test_next_round_distinguishes_a_reported_zero_write_from_absence(field, monkeypatch):
    from ouroboros import pricing
    from ouroboros.loop_llm_call import _record_round_cache_facts
    from ouroboros.transcript_prefix import previous_cache_fact

    inputs = []
    monkeypatch.setattr(pricing, "estimate_cost_optional", lambda *args, cache_usage, **kw: inputs.append(cache_usage))
    details = {"cached_tokens": 0}
    if field is not None:
        details[field] = 0
    _, usage = _normalize(_body(_message("Done."), usage={**USAGE, "input_tokens_details": details}))
    assert "cache_write_tokens" not in usage
    assert inputs == [{"cached_tokens": 0, "cache_write_tokens": 0 if field else None,
                       "cache_write_tokens_by_ttl": None, "prompt_cache_ttl": None}]
    history = {}
    _record_round_cache_facts(history, usage, round_idx=1, model=MODEL, provider="openai")
    expected = "write unknown" if field is None else "write 0 tokens"
    assert expected in previous_cache_fact(history)


@pytest.mark.parametrize("charge", [0, 0.0123], ids=["reported-zero", "reported-charge"])
def test_a_reported_response_charge_reaches_the_ledger_and_the_loop_alike(charge, monkeypatch):
    """A Response's own ``total_cost_usd`` is the settled amount in both lanes; a catalog estimate never replaces it."""
    from ouroboros import pricing
    from ouroboros._usage_response import usage_from_response

    monkeypatch.setattr(pricing, "estimate_cost_optional", lambda *args, **kwargs: 0.99)
    body = _body(_message("Done."), total_cost_usd=charge)
    _facts, ledger_cost, ledger_final = usage_from_response(_Response(body))
    _message_, usage = _normalize(body)
    loop_cost, _model, _provider, estimated = pricing.normalize_usage_cost(usage, model=MODEL, use_local=False,
                                                                           provider="openai")
    assert ledger_cost == usage["cost"] == loop_cost == charge
    assert ledger_final is usage["cost_final"] is True and estimated is False


def test_absent_usage_stays_absent_never_zero():
    _message_, usage = _normalize(_body(_message("Done."), usage=None))
    assert "prompt_tokens" not in usage and "completion_tokens" not in usage and usage["cost"] is None


def test_completed_commentary_is_healthy_intermediate_progress():
    message, usage = _normalize(_body(REASONING, _message("I will look first.", "commentary")))
    assert usage["response_finish_reason"] == "commentary"
    assert usage_reply_usability(usage, message) == "intermediate"
    final_message, final_usage = _normalize(_body(_message("Answer.", "final_answer")))
    assert final_usage["response_finish_reason"] == "stop"
    assert finish_reason_field(usage, message) == finish_reason_field(final_usage, final_message) == {}
    assert usage_reply_usability(final_usage, final_message) == "usable"


_TITLE_REPLIES = [
    ((REASONING, _message("I will weigh two names.", "commentary", ident="m1"),
      _message("Harbor map", "final_answer", ident="m2")), "Harbor map"),
    ((_message("Harbor map", "final_answer"),), "Harbor map"),
    ((_message("Harbor map"),), "Harbor map"),  # a model that marks no phase: its text is its answer
    ((_message("I will weigh two names.", "commentary"),), ""),  # progress, never a title
    ((_message("Harbor map", "final_answer", ident="m1"), _message("Checking once more.", "commentary", ident="m2")), ""),
    ((REASONING, REFUSAL), ""),
]


@pytest.mark.parametrize(("items", "title"), _TITLE_REPLIES)
def test_a_responses_reply_names_a_project_only_by_its_final_answer(items, title):
    from ouroboros.project_naming import visible_model_title

    message, usage = _normalize(_body(*items))
    assert visible_model_title(message, usage) == title
    assert message["content"] == visible_text(items), "the conversation, log and accounting text is unchanged"


def test_the_light_namer_round_trips_responses_replies_to_the_selected_title(monkeypatch):
    from ouroboros import project_naming

    client = LLMClient(api_key="k")
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", f"openai::{MODEL}")  # Light's pair; the explicit lane below is cloud
    sends = _install(monkeypatch, client, [_body(*items) for items, _title in _TITLE_REPLIES])
    got = [project_naming.llm_project_name("Name the harbor map", llm_client=client, use_local=False, single_attempt=True)
           for _items, _title in _TITLE_REPLIES]
    assert got == [title for _items, title in _TITLE_REPLIES]
    assert len(sends) == len(_TITLE_REPLIES), "one physical send per naming call"


@pytest.mark.parametrize(("items", "finish"), [
    ((REASONING, REFUSAL), "refusal"),
    ((REASONING, _message("Let me check first.", "commentary"), REFUSAL), "refusal"),  # never intermediate progress
    ((REASONING, REFUSAL, _call()), "tool_calls"),  # complete calls keep their own finish and run
])
def test_a_completed_refusal_ends_as_the_providers_refusal_in_its_own_words(items, finish):
    message, usage = _normalize(_body(*items))
    assert message["refusal"] == "I can't help with that request." and usage["response_finish_reason"] == finish
    assert usage_reply_usability(usage, message) == ("unusable" if finish == "refusal" else "usable")


@pytest.mark.parametrize("reason", ["content_filter", "max_messages", "steered", None])
def test_unsuitable_incomplete_terminals_are_no_result_and_never_executable(reason):
    message, usage = _normalize(_body(_message('{"verdict": "PASS"}', status="incomplete"),
                                      _call(), status="incomplete", reason=reason))
    assert "tool_calls" not in message  # a call of a reply that did not complete never runs
    assert usage["response_status"] == "incomplete" and usage["response_finish_reason"] == reason
    assert usage_reply_usability(usage, message) == "unusable"
    assert [item["type"] for item in usage["response_withheld_output"]] == ["function_call"]
    assert usage["prompt_tokens"] == 1000  # spend is kept whatever the usability
    assert message[RESPONSES_RECEIPT_KEY]["status"] == "incomplete"  # original items retained, never replayed


def test_output_limit_incomplete_keeps_the_genuine_cut_semantics():
    message, usage = _normalize(_body(_message("partial", status="incomplete"), status="incomplete",
                                      reason="max_output_tokens"))
    assert usage["response_finish_reason"] == "max_output_tokens"
    assert finish_reason_field(usage, message) == {"finish_reason": "max_output_tokens"}
    assert usage_reply_usability(usage, message) == "usable"  # the existing cut recovery reads it


@pytest.mark.parametrize("details,expected", [({}, {}), ({"reason": None}, {"finish_reason": None}),
    ({"reason": "other-ending"}, {"finish_reason_unrecognized": True})])
def test_incomplete_reason_presence_precedes_responses_normalization(details, expected):
    body = _body(_message("part", status="incomplete"), status="incomplete")
    body["incomplete_details"] = details
    message, usage = _normalize(body)
    assert usage_reply_usability(usage, message) == "unusable"
    assert finish_reason_field(usage, message) == expected


def test_failed_reply_is_a_provider_body_error_with_its_output_retained():
    message, usage = _normalize(_body(_message("half an answer", status="incomplete"), status="failed",
                                      error={"code": "server_error", "message": "The server had an error."}))
    assert message["content"] == "" and "response_finish_reason" not in usage
    assert usage["provider_error"]["code"] == 500 and usage["response_status"] == "failed"
    assert usage["response_withheld_output"][0]["text"] == "half an answer"
    assert reply_usability(None, "failed", message) == "unusable"


def test_unknown_items_and_server_transformations_are_disclosed():
    transformations = [{"id": "rs_0", "type": "reasoning", "action": "drop", "reason": "prefix_mismatch"}]
    _message_, usage = _normalize(_body({"id": "ws_1", "type": "web_search_call"}, _message("Done."),
                                        input_transformations=transformations, reasoning={"context": "all_turns"}))
    assert usage["response_unexpected_items"] == ["web_search_call"]
    assert usage["response_input_transformations"] == transformations
    assert usage["response_reasoning_context"] == "all_turns"


def test_provider_usage_cannot_spoof_host_terminal_facts():
    completion, _facts = completion_view(_body(_message("Done.")))
    completion["usage"].update(response_status="incomplete", capacity_input_tokens=123,
                               reported_model="wrong model", route_notice="wrong route")
    message, usage = LLMClient(api_key="k")._normalize_remote_response(
        {"choices": completion["choices"], "usage": completion["usage"]},
        {**_target(), "api_surface": "chat_completions"}, skip_cost_fetch=True)
    assert "response_status" not in usage and usage_reply_usability(usage, message) == "usable"
    assert {"capacity_input_tokens", "reported_model", "route_notice"}.isdisjoint(usage)


@pytest.mark.parametrize("surface", ["responses", "chat_completions"])
def test_a_reply_names_its_own_model_beside_the_target_it_is_priced_under(surface):
    """``reported_model`` is the reply's own outer ``model``, never a usage extension's; ``resolved_model`` stays
    the request target the price and ledger row are kept under, and a reply that names no model states none."""
    target = {**_target(), "api_surface": surface}

    def reply(model):
        body = _body(_message("Done."), usage={**USAGE, "reported_model": "wrong model"}, model=model)
        if surface == "responses":
            return body
        completion, _facts = completion_view(body)
        return {"choices": completion["choices"], "usage": completion["usage"], "model": model}

    _message_, named = _normalize(reply("vendor/served-2026"), target)
    assert (named["reported_model"], named["resolved_model"]) == ("vendor/served-2026", f"openai/{MODEL}")
    _message_, unnamed = _normalize(reply(None), target)
    assert "reported_model" not in unnamed and unnamed["resolved_model"] == f"openai/{MODEL}"


# --- custody -------------------------------------------------------------------------------------------

def _assistant(message):
    return {"role": "assistant", **{key: value for key, value in message.items() if key != "role"}}


def test_a_completed_turn_replays_whole_on_its_exact_route_only():
    message, _usage = _normalize(_body(REASONING, _message("Reading.", "commentary"), _call()))
    history = [{"role": "user", "content": "go"}, _assistant(message),
               {"role": "tool", "tool_call_id": "call_1", "content": "body"}]
    target = _target()
    items = input_items(target, history)
    assert items[1:4] == [REASONING, _message("Reading.", "commentary"), _call()]
    assert items[4] == {"type": "function_call_output", "call_id": "call_1", "output": "body"}
    assert len(target[REPLAYED_TARGET_KEY]) == 1
    for other in (_target(resolved_model="gpt-6.1-sol"), _target(connection="work"),
                  _target(base_url="https://proxy.example/v1")):
        assert input_items(other, history)[1] == {"role": "assistant", "content": "Reading."}


@pytest.mark.parametrize("case", ["exact", "other-connection", "no-stamp", "changed-item", "changed-result"])
def test_consumed_turn_separates_this_sends_native_replay_and_visible_exchange(tmp_path, monkeypatch, case):
    from ouroboros.context_compaction import context_units
    from ouroboros.model_send_seal import persist_physical_candidate, read_context_exposure
    from ouroboros.context_source_view import restore_context_exposure
    from ouroboros.openai_responses_custody import mark_consumed

    texts = [_message("Part one.", "commentary")]
    if case != "no-stamp":
        texts.append(_message("Part two.", "commentary", ident="msg_2"))
    first, _ = _normalize(_body(REASONING, *texts, _call()))
    rows = [_assistant(first), {"role": "tool", "tool_call_id": "call_1", "content": "ok"}]
    target = _target()
    input_items(target, rows)
    rows.append(mark_consumed({"role": "assistant", "content": "Ready."}, target))
    if case == "other-connection":
        target["connection"] = "other"
    candidate = json.loads(json.dumps({"input": input_items(target, rows)}, sort_keys=True))
    if case == "changed-item":
        candidate["input"][1]["phase"] = "final_answer"
    if case == "changed-result":
        next(item for item in candidate["input"] if item.get("type") == "function_call_output")["output"] = "no"
    # An old row-only manifest has no replay witness, even on the right connection.
    def capture(payload, _request, *, exposure=None):
        return exposure(payload) if exposure else None
    monkeypatch.setattr(llm_fallback, "_candidate_before_dispatch", capture)
    facts = {} if case == "no-stamp" else {"exposure_facts": llm_fallback._before_dispatch(target, candidate, None)}
    saved = persist_physical_candidate(tmp_path, task_id="proof", attempt_id="wire", candidate=candidate, candidate_facts=facts)
    unit, plain = context_units(rows, scope="dialogue")
    _, exposed = read_context_exposure(tmp_path, saved["manifest_ref"], task_id="proof", messages=rows)
    # A different connection keeps the complete visible exchange, but cannot attest the native receipt.
    complete = case in {"exact", "other-connection"}
    assert [row["unit_id"] for row in exposed] == ([unit.unit_id, plain.unit_id] if complete else [plain.unit_id])
    if complete:
        assert exposed[0].get("replay_field") == ("omitted" if case == "other-connection" else None)
    if case == "no-stamp":
        view = {"revision": "old", "messages": rows, "physical_source_ref": saved["manifest_ref"], "exposure_version": 2,
                "exposed_units": [{"unit_id": unit.unit_id, "raw_sha256": unit.raw_sha256}]}
        ctx = SimpleNamespace(_last_context_observation=view, task_id="proof", drive_root=tmp_path)
        restore_context_exposure(ctx, rows)
        assert view["exposed_units"] == list(exposed)


@pytest.mark.parametrize(("route", "damage"), [
    ("other", "none"), ("other", "short"), ("other", "swapped"), ("other", "rebound"),
    ("exact", "none"), ("exact", "swapped"), ("legacy", "none"), ("legacy", "swapped"),
    ("active", "none"), ("chat", "none"), ("chat", "rebound"),
])
def test_an_answered_responses_exchange_proves_order_on_its_actual_shape(tmp_path, monkeypatch, route, damage):
    from ouroboros.context_compaction import context_units
    from ouroboros.model_send_seal import EXPOSURE_ATOMS_BASIS, persist_physical_candidate
    from ouroboros.openai_responses_custody import mark_consumed
    from ouroboros.tools.compact_context import record_context_view

    first, _ = _normalize(_body(REASONING, _message("Part one."), _message("Part two.", ident="msg_2"),
                                _call(), _call("call_2")))
    rows = [{"role": "user", "content": "Compare two paint samples."}, _assistant(first),
            {"role": "tool", "tool_call_id": "call_1", "content": "the first sample is purple"},
            {"role": "tool", "tool_call_id": "call_2", "content": "the second sample is orange"}]
    target = _target()
    input_items(target, rows)
    if route != "active":
        rows.append(mark_consumed({"role": "assistant", "content": "Ready."}, target))
    expected_units = context_units(rows, scope="dialogue")
    target = _target(connection="other") if route in {"other", "legacy", "active"} else _target()
    if route == "chat":
        candidate = {"messages": [{"role": "user", "content": rows[0]["content"]},
            {"role": "assistant", "content": first["content"], "tool_calls": copy.deepcopy(first["tool_calls"])},
            *copy.deepcopy(rows[2:4]), {"role": "assistant", "content": "Ready."}]}
        output_positions = (2, 3)
    else:
        candidate = {"input": input_items(target, rows)}
        output_positions = tuple(i for i, item in enumerate(candidate["input"]) if item.get("type") == "function_call_output")
    physical = candidate.get("input", candidate.get("messages"))
    left, right = output_positions
    if damage == "short":
        physical[left]["output"] = "the first sample"
    elif damage == "swapped":
        physical[left], physical[right] = physical[right], physical[left]
    elif damage == "rebound":
        # Same tool, arguments, result and order: only the call and result's shared identity differs.
        if route == "chat":
            physical[1]["tool_calls"][0]["id"] = physical[left]["tool_call_id"] = "fresh_call"
        else:
            call = next(item for item in physical if item.get("type") == "function_call")
            call["call_id"] = physical[left]["call_id"] = "fresh_call"

    monkeypatch.setattr(llm_fallback, "_candidate_before_dispatch",
                        lambda payload, _request, *, exposure=None: exposure(payload) if exposure else None)
    facts = llm_fallback._before_dispatch(target, candidate, None) if route != "chat" else None
    if route == "legacy":
        from ouroboros.context_source_view import ordered_wire_exchanges

        # Only an old observation reconstructs the span; a new writer's empty
        # verified map says no span was bound, and must not get a second interpretation.
        assert ordered_wire_exchanges(candidate) and ordered_wire_exchanges(candidate, responses_spans={}) == {}
        facts = {"exposure_atoms_basis": EXPOSURE_ATOMS_BASIS, "exposure_atoms": facts["exposure_atoms"]}
    saved = persist_physical_candidate(tmp_path, task_id="proof", attempt_id="wire", candidate=candidate,
                                      candidate_facts={"exposure_facts": facts})
    ctx = SimpleNamespace(drive_root=tmp_path, task_id="proof")
    record_context_view(ctx, rows, [], physical_capture=SimpleNamespace(candidate_manifest_ref=saved["manifest_ref"], attempt_id="wire"))
    shown = ctx._last_context_observation["exposed_units"]
    if route == "active":
        assert not expected_units and not shown
        return
    unit, plain = expected_units
    assert any(ref["unit_id"] == plain.unit_id for ref in shown)
    exchange = [ref for ref in shown if ref["unit_id"] == unit.unit_id]
    if damage != "none":
        assert exchange == []
    else:
        [ref] = exchange
        assert ref["raw_sha256"] == unit.raw_sha256
        assert ref.get("replay_field") == {"exact": None, "legacy": "unknown"}.get(route, "omitted")


@pytest.mark.parametrize("items", ["message_then_call", "message_around_call", "call_then_message"])
@pytest.mark.parametrize("route", ["exact", "other", "chat"])
def test_a_responses_message_after_a_call_is_order_only_its_exact_items_prove(tmp_path, monkeypatch, route, items):
    """A Responses reply (synthetic) whose message follows its call has a canonical row of the same words and call,
    text first. Its exact items prove the turn; the flat copy on another connection or a Chat lane says another order and
    proves nothing. A reply that showed its message first is proven by either copy; the plain answer always is."""
    from ouroboros.context_compaction import context_units
    from ouroboros.model_send_seal import persist_physical_candidate
    from ouroboros.openai_responses_custody import mark_consumed
    from ouroboros.tools.compact_context import record_context_view

    shown = {"message_then_call": [_message("Part one."), _call()],
             "message_around_call": [_message("Part one."), _call(), _message("Part two.", ident="msg_2")],
             "call_then_message": [_call(), _message("Part two.", ident="msg_2")]}[items]
    first, _ = _normalize(_body(REASONING, *shown))
    assert first["content"] == {"call_then_message": "Part two."}.get(items, "Part one.\n\nPart two."
                                                                      if items == "message_around_call" else "Part one.")
    rows = [{"role": "user", "content": "Compare the paint sample."}, _assistant(first),
            {"role": "tool", "tool_call_id": "call_1", "content": "the sample is purple"}]
    target = _target()
    input_items(target, rows)
    rows.append(mark_consumed({"role": "assistant", "content": "Ready."}, target))
    unit, plain = context_units(rows, scope="dialogue")
    if route == "chat":
        candidate = {"messages": [{"role": "user", "content": rows[0]["content"]}, {
            "role": "assistant", "content": first["content"], "tool_calls": copy.deepcopy(first["tool_calls"])},
            copy.deepcopy(rows[2]), {"role": "assistant", "content": "Ready."}]}
        facts = None
    else:
        sending = _target(connection="other") if route == "other" else target
        candidate = {"input": input_items(sending, rows)}
        monkeypatch.setattr(llm_fallback, "_candidate_before_dispatch",
                            lambda payload, _request, *, exposure=None: exposure(payload) if exposure else None)
        facts = llm_fallback._before_dispatch(sending, candidate, None)
    saved = persist_physical_candidate(tmp_path, task_id="proof", attempt_id="wire", candidate=candidate,
                                       candidate_facts={"exposure_facts": facts})
    ctx = SimpleNamespace(drive_root=tmp_path, task_id="proof")
    record_context_view(ctx, rows, [], physical_capture=SimpleNamespace(candidate_manifest_ref=saved["manifest_ref"],
                                                                         attempt_id="wire"))
    shown_refs = ctx._last_context_observation["exposed_units"]
    assert any(ref["unit_id"] == plain.unit_id for ref in shown_refs)
    exchange = [ref for ref in shown_refs if ref["unit_id"] == unit.unit_id]
    if route == "exact" or items == "message_then_call":
        [ref] = exchange
        assert ref["raw_sha256"] == unit.raw_sha256
        assert ref.get("replay_field") == (None if route == "exact" else "omitted")
    else:
        assert exchange == []


@pytest.mark.parametrize(("route", "status", "case"), [
    ("exact", "completed", "whole"), ("model", "completed", "whole"), ("endpoint", "completed", "whole"),
    ("chat", "completed", "whole"), ("exact", "incomplete", "whole"), ("chat", "incomplete", "whole"),
    ("chat", "completed", "short"), ("chat", "incomplete", "short"), ("model", "incomplete", "damaged"),
    ("chat", "completed", "one-of-two"), ("exact", "completed", "both"),
])
def test_receipt_bearing_prose_needs_one_whole_visible_copy(tmp_path, monkeypatch, route, status, case):
    from ouroboros.context_compaction import context_units
    from ouroboros.llm_messages import project_wire_messages
    from ouroboros.loop_output_exhaustion import kept_assistant_fields
    from ouroboros.model_send_seal import persist_physical_candidate, read_context_exposure
    from ouroboros.openai_responses_custody import mark_consumed
    import ouroboros.observability as observability

    items = [REASONING, _message("The first swatch is teal.", "commentary"),
             _message("The second is coral.", status=status, ident="msg_2")]
    if status == "incomplete":
        items.append(_call(status="incomplete"))  # the adapter keeps words, never the unfinished call
    normalized, _ = _normalize(_body(*items, status=status, reason="max_output_tokens"))
    text = "The first swatch is teal.\n\nThe second is coral."
    assert normalized["content"] == text and not normalized.get("tool_calls")
    source = {"role": "assistant", "content": text, **kept_assistant_fields(normalized)}
    user = {"role": "user", "content": "Compare two swatches."}
    origin = _target()
    input_items(origin, [user, source])
    assert (REPLAYED_TARGET_KEY in origin) is (status == "completed")
    later = mark_consumed({"role": "assistant", "content": "Ready."}, origin)
    if case == "damaged":
        source[RESPONSES_RECEIPT_KEY]["items_sha256"] = "0" * 64
    twins = [{"role": "assistant", "content": text}] if case in {"one-of-two", "both"} else []
    rows = [user, source, *twins, later]
    sent = [user, source, later] if case == "one-of-two" else rows
    if route == "chat":
        physical = project_wire_messages(scrub_native_custody(sent))
        if case == "short":
            physical[1]["content"] = text[:-8]
        candidate, facts = {"messages": physical}, None
    else:
        target = _target(**{"model": {"resolved_model": "example-other"},
                             "endpoint": {"base_url": "https://other.example/v1"}}.get(route, {}))
        candidate = {"input": input_items(target, sent)}
        monkeypatch.setattr(llm_fallback, "_candidate_before_dispatch",
                            lambda payload, _request, *, exposure=None: exposure(payload))
        facts = llm_fallback._before_dispatch(target, candidate, None)
    saved = persist_physical_candidate(tmp_path, task_id="proof", attempt_id="wire", candidate=candidate,
                                       candidate_facts={"exposure_facts": facts})

    def no_payload_read(*_args, **_kwargs):
        pytest.fail("a modern sealed exchange must not reread the wire payload")

    monkeypatch.setattr(observability, "read_blob_ref", no_payload_read)
    before, *extra, last = context_units(rows, scope="dialogue")
    _, exposed = read_context_exposure(tmp_path, saved["manifest_ref"], task_id="proof", messages=rows)
    expected = [{"unit_id": last.unit_id, "raw_sha256": last.raw_sha256}]
    if case in {"whole", "both"}:
        native = route == "exact" and status == "completed"
        expected[0:0] = [{"unit_id": before.unit_id, "raw_sha256": before.raw_sha256,
                         **({} if native else {"replay_field": "omitted"})},
                        *({"unit_id": unit.unit_id, "raw_sha256": unit.raw_sha256} for unit in extra)]
    assert list(exposed) == expected


@pytest.mark.parametrize("consumed", [False, True], ids=["active", "consumed"])
def test_a_flat_carrier_on_a_replayed_turn_is_named_and_never_costs_its_proof(tmp_path, monkeypatch, consumed):
    """The exact items replay whole and prove the unit with its result; the row's flat reasoning (synthetic label M)
    is no Responses input and is named omitted. An active turn still stays out of every selection."""
    from ouroboros.context_compaction import context_units
    from ouroboros.model_send_seal import persist_physical_candidate, read_context_exposure
    from ouroboros.openai_responses_custody import mark_consumed

    first, _ = _normalize(_body(REASONING, _message("Reading.", "commentary"), _call()))
    rows = [{**_assistant(first), "reasoning": "Synthetic label M."},
            {"role": "tool", "tool_call_id": "call_1", "content": "ok"}]
    target = _target()
    input_items(target, rows)
    if consumed:
        rows.append(mark_consumed({"role": "assistant", "content": "Ready."}, target))
    candidate = json.loads(json.dumps({"input": input_items(target, rows)}, sort_keys=True))
    assert "Synthetic label M." not in json.dumps(candidate)
    monkeypatch.setattr(llm_fallback, "_candidate_before_dispatch",
                        lambda payload, _request, *, exposure=None: exposure(payload) if exposure else None)
    saved = persist_physical_candidate(tmp_path, task_id="proof", attempt_id="wire", candidate=candidate,
                                       candidate_facts={"exposure_facts": llm_fallback._before_dispatch(target, candidate, None)})
    units = context_units(rows, scope="dialogue")
    _, exposed = read_context_exposure(tmp_path, saved["manifest_ref"], task_id="proof", messages=rows)
    assert responses_tool_unit_active(rows, 0, 1) is not consumed
    if not consumed:  # an active native turn is no unit at all: nothing to prove, name or select
        assert not units and exposed == ()
        return
    assert exposed[0] == {"unit_id": units[0].unit_id, "raw_sha256": units[0].raw_sha256, "replay_field": "omitted"}


@pytest.mark.parametrize("damage", ["none", "short_result"])
def test_a_consumed_turn_shows_its_canonical_exchange_on_the_native_anthropic_lane(damage):
    """The direct Anthropic lane sends a consumed Responses turn as its canonical text, call and result, in order: that
    proves the unit (its native items, never on this lane, are named omitted); a shortened result proves nothing."""
    from ouroboros.anthropic_native_custody import anthropic_replay_scope
    from ouroboros.context_compaction import context_units
    from ouroboros.llm import LLMClient
    from ouroboros.llm_anthropic import anthropic_exposed_units, anthropic_wire_exposure
    from ouroboros.openai_responses_custody import mark_consumed

    first, _ = _normalize(_body(REASONING, _message("Part one.", "commentary"), _call()))
    rows = [{"role": "user", "content": "go"}, _assistant(first), {"role": "tool", "tool_call_id": "call_1", "content": "ok"}]
    target = _target()
    input_items(target, rows)
    rows.append(mark_consumed({"role": "assistant", "content": "Ready."}, target))
    unit, plain = context_units(rows, scope="dialogue")
    with anthropic_replay_scope():
        _system, physical = LLMClient.__new__(LLMClient)._build_anthropic_messages(rows, None)
    assert "encrypted_content" not in json.dumps(physical)
    if damage == "short_result":
        result = next(block for row in physical for block in row["content"] if block["type"] == "tool_result")
        result["content"] = "o"
    shown = [{"unit_id": unit.unit_id, "raw_sha256": unit.raw_sha256, "replay_field": "omitted"}] if damage == "none" else []
    assert list(anthropic_exposed_units(rows, anthropic_wire_exposure(physical))) == [
        *shown, {"unit_id": plain.unit_id, "raw_sha256": plain.raw_sha256}]


def _reply(shown, text, *calls):
    """A normalized reply (synthetic) of reasoning, text and calls, with what ``shown`` adds to what its row holds."""
    said = _message(text, "commentary" if calls else None)
    if shown == "annotation":
        said["content"][0]["annotations"] = [{"type": "url_citation", "url": "https://swatch.example/teal",
                                              "title": "Teal swatch", "start_index": 0, "end_index": 4}]
    searched = [{"id": "ws_1", "type": "web_search_call", "status": "completed"}] if shown == "server_item" else []
    return _normalize(_body(REASONING, *searched, said, *calls))[0]


@pytest.mark.parametrize("shown", ["its_row", "annotation", "server_item"])
@pytest.mark.parametrize("route", ["exact", "other", "chat", "anthropic", "live"])
def test_a_consumed_reply_is_proven_by_its_replay_or_by_a_row_that_holds_it_whole(tmp_path, monkeypatch, route, shown):
    """Off its own route a consumed reply (synthetic) travels as its row's text and call. That copy proves the finished
    unit when the row holds all the reply showed; an annotation or a server item is shown content only the exact replay
    carries. The plain answer after it is proven in every case."""
    from ouroboros.anthropic_native_custody import anthropic_replay_scope
    from ouroboros.context_compaction import context_units, exposed_context_units
    from ouroboros.llm_anthropic import anthropic_exposed_units, anthropic_wire_exposure
    from ouroboros.llm_messages import project_wire_messages
    from ouroboros.model_send_seal import persist_physical_candidate, read_context_exposure
    from ouroboros.openai_responses_custody import mark_consumed

    rows = [{"role": "user", "content": "go"}, _assistant(_reply(shown, "Teal, as the page says.", _call())),
            {"role": "tool", "tool_call_id": "call_1", "content": "ok"}]
    origin = _target()
    input_items(origin, rows)
    rows.append(mark_consumed({"role": "assistant", "content": "Ready."}, origin))
    unit, plain = context_units(rows, scope="dialogue")
    if route == "live":
        exposed = exposed_context_units(rows, copy.deepcopy(rows))
    elif route == "anthropic":
        with anthropic_replay_scope():
            _system, physical = LLMClient.__new__(LLMClient)._build_anthropic_messages(rows, None)
        exposed = anthropic_exposed_units(rows, anthropic_wire_exposure(physical))
    else:
        target, facts = _target(connection="" if route == "exact" else "other"), None
        candidate = {"messages": project_wire_messages(scrub_native_custody(rows))}
        if route != "chat":
            candidate = {"input": input_items(target, rows)}
            monkeypatch.setattr(llm_fallback, "_candidate_before_dispatch",
                                lambda payload, _request, *, exposure=None: exposure(payload))
            facts = llm_fallback._before_dispatch(target, candidate, None)
        saved = persist_physical_candidate(tmp_path, task_id="proof", attempt_id="wire", candidate=candidate,
                                           candidate_facts={"exposure_facts": facts})
        _, exposed = read_context_exposure(tmp_path, saved["manifest_ref"], task_id="proof", messages=rows)
    field = {} if route in {"exact", "live"} else {"replay_field": "omitted"}
    proven = [{"unit_id": unit.unit_id, "raw_sha256": unit.raw_sha256, **field}] if (
        shown == "its_row" or route == "exact") else []
    assert list(exposed) == [*proven, {"unit_id": plain.unit_id, "raw_sha256": plain.raw_sha256}]


@pytest.mark.parametrize("shown", ["its_row", "annotation", "server_item"])
def test_a_reply_back_on_its_own_route_is_proven_only_where_its_row_held_it_whole(tmp_path, monkeypatch, shown):
    """A route change discards every receipt, and the return replays nothing: a finished call turn and a plain answer
    (synthetic) travel home as text and call. Each is proven only where its row held all the reply showed; a later row
    of the same words is proven by a copy of its own alone."""
    from ouroboros.context_compaction import context_units
    from ouroboros.loop_output_exhaustion import kept_assistant_fields
    from ouroboros.loop_routes import working_messages_on_model_switch
    from ouroboros.model_send_seal import persist_physical_candidate, read_context_exposure
    from ouroboros.openai_responses_custody import mark_consumed

    home, away, origin = f"openai::{MODEL}", "openrouter::other/fixture", _target()
    answer = _reply(shown, "Done: teal.")
    view = [{"role": "user", "content": "go"}, _assistant(_reply(shown, "Teal, as the page says.", _call())),
            {"role": "tool", "tool_call_id": "call_1", "content": "ok"}]
    input_items(origin, view)
    view += [mark_consumed({"role": "assistant", "content": answer["content"], **kept_assistant_fields(answer)}, origin),
             {"role": "assistant", "content": answer["content"]}]
    saved = json.dumps(working_messages_on_model_switch(view, home, away))
    rows = working_messages_on_model_switch(json.loads(saved), away, home)
    monkeypatch.setattr(llm_fallback, "_candidate_before_dispatch",
                        lambda payload, _request, *, exposure=None: exposure(payload))

    def proven(name, sent):
        target, root = _target(), tmp_path / name
        candidate = {"input": input_items(target, sent)}
        assert REPLAYED_TARGET_KEY not in target
        facts = llm_fallback._before_dispatch(target, candidate, None)
        kept = persist_physical_candidate(root, task_id="proof", attempt_id="wire", candidate=candidate,
                                          candidate_facts={"exposure_facts": facts})
        return list(read_context_exposure(root, kept["manifest_ref"], task_id="proof", messages=rows)[1])

    turn, said, plain = ({"unit_id": unit.unit_id, "raw_sha256": unit.raw_sha256}
                         for unit in context_units(rows, scope="dialogue"))
    whole = shown == "its_row"
    assert proven("both", rows) == [*([turn, said] if whole else []), plain]
    assert proven("one", rows[:-1]) == ([turn] if whole else [])


def test_an_edited_or_partly_answered_turn_projects_canonically_without_item_ids():
    message, _usage = _normalize(_body(REASONING, _message("Reading.", "commentary"), _call()))
    edited = {**_assistant(message), "content": "Reading (folded)."}
    assert input_items(_target(), [edited, {"role": "tool", "tool_call_id": "call_1", "content": "b"}])[0] == {
        "role": "assistant", "content": "Reading (folded)."}
    unanswered = input_items(_target(), [_assistant(message)])
    assert all("id" not in item for item in unanswered)
    assert unanswered[1]["type"] == "function_call" and "encrypted_content" not in json.dumps(unanswered)


def test_receipts_never_reach_another_route_or_a_public_view():
    message, _usage = _normalize(_body(REASONING, _message("Answer.", "final_answer")))
    row = _assistant(message)
    assert RESPONSES_RECEIPT_KEY not in scrub_native_custody([row])[0]
    chat_copy = LLMClient._copy_messages_with_cache_policy([row], allow_message_cache_control=False,
                                                           flatten_tool_content_blocks=True)
    assert RESPONSES_RECEIPT_KEY not in chat_copy[0]
    switched = LLMClient.sanitize_reasoning_on_model_switch([row], "openai::gpt-6.1-terra", "openai::gpt-6.1-sol")
    assert RESPONSES_RECEIPT_KEY not in switched[0]
    assert RESPONSES_RECEIPT_KEY not in public_custody_projection(row)
    projected = observability_custody_projection(row)["_openai_responses_custody"]
    assert projected["item_types"] == ["reasoning", "message"] and "OPAQUE" not in json.dumps(projected)
    assert context_custody_proxy(row)["_openai_responses_opaque_bytes"]  # the replayed bytes are still sized
    sealed = physical_custody_projection({"model": MODEL, "input": [REASONING, _message("Answer.")]})
    assert "OPAQUE-ENCRYPTED" not in json.dumps(sealed) and sealed["input"][0]["id"] == "rs_1"


def test_a_replayed_turn_stays_active_until_an_answered_request_consumed_it():
    first, _usage = _normalize(_body(REASONING, _message("Reading.", "commentary"), _call()))
    history = [_assistant(first), {"role": "tool", "tool_call_id": "call_1", "content": "b"}]
    assert responses_tool_unit_active(history, 0, 1)
    target = _target()
    input_items(target, history)
    answer, _usage = _normalize(_body(_message("Done.", "final_answer", ident="msg_2")), target)
    assert answer[RESPONSES_CONSUMED_KEY] == [first[RESPONSES_RECEIPT_KEY]["items_sha256"]]
    assert not responses_tool_unit_active([*history, _assistant(answer)], 0, 1)


def test_a_long_transcript_is_read_in_place_for_each_turn():
    """A turn's replay reads its own results, and the active check stops at the answer that consumed it: no more reads
    than rows. A copy of the rest of the transcript for every turn would read four hundred rows here."""
    class Rows(list):
        reads = 0

        def __getitem__(self, index):
            self.reads += len(range(*index.indices(len(self)))) if isinstance(index, slice) else 1
            return super().__getitem__(index)

    first, _usage = _normalize(_body(REASONING, _message("Reading.", "commentary"), _call()))
    answered = {**_assistant(first), RESPONSES_CONSUMED_KEY: [first[RESPONSES_RECEIPT_KEY]["items_sha256"]]}
    rows, target = Rows([answered, {"role": "tool", "tool_call_id": "call_1", "content": "b"}] * 20), _target()
    input_items(target, rows)
    assert len(target[REPLAYED_TARGET_KEY]) == 20 and rows.reads <= len(rows)
    rows.reads = 0
    active = [responses_tool_unit_active(rows, start, start + 1) for start in range(0, len(rows), 2)]
    assert active == [False] * 19 + [True] and rows.reads <= len(rows)


# --- stream ----------------------------------------------------------------------------------------------

def _feed(*events):
    accumulator = ResponsesAccumulator()
    for event in events:
        accumulator.accept(event["type"], json.dumps(event))
    return accumulator


def test_stream_settles_only_on_a_terminal_response_event():
    created = {"type": "response.created", "response": {"id": "resp_1", "status": "in_progress", "output": []}}
    done = {"type": "response.output_item.done", "output_index": 0, "item": _message("hi")}
    with pytest.raises(IncompleteProviderStream):
        _feed(created, {"type": "response.output_text.delta", "delta": "hi"}, done).result()
    body = _feed(created, done, {"type": "response.completed", "response": {
        "id": "resp_1", "status": "completed", "output": [], "usage": USAGE}}).result()
    assert body["output"] == [_message("hi")] and body["status"] == "completed"
    with pytest.raises(ProviderStreamError):
        _feed(created, {"type": "error", "code": "server_error", "message": "boom"})


# --- public call sites ---------------------------------------------------------------------------------

def test_tool_less_one_shot_call_gets_typed_non_success_before_parsing(monkeypatch):
    client = LLMClient(api_key="k")
    _install(monkeypatch, client, [
        _body(_message('{"safe": true}', "commentary")),
        _body(_message('{"safe": true}', status="incomplete"), status="incomplete", reason="content_filter"),
        _body(REFUSAL),
        _body(_message('{"safe": true}', "final_answer")),
    ])
    for usability in ("intermediate", "unusable", "unusable"):
        with pytest.raises(UnusableReplyError) as raised:
            client.chat([{"role": "user", "content": "judge"}], "openai::gpt-6.1-terra")
        assert raised.value.usability == usability and raised.value.usage["prompt_tokens"] == 1000
    assert raised.value.reply_message["refusal"] == "I can't help with that request."  # the refusal's own words
    message, _usage = client.chat([{"role": "user", "content": "judge"}], "openai::gpt-6.1-terra")
    assert json.loads(message["content"]) == {"safe": True}


def test_an_output_cut_is_no_one_shot_result_but_stays_main_s_to_recover(monkeypatch):
    """A tool-less caller has no output-cut recovery: a reply its provider left incomplete at the limit is refused
    typed even when its text is valid JSON. A tool loop gets the same reply back, usable, for its own recovery."""
    client = LLMClient(api_key="k")
    cut = _body(_message('{"safe": true}', status="incomplete"), status="incomplete", reason="max_output_tokens")
    _install(monkeypatch, client, [cut, cut])
    with pytest.raises(UnusableReplyError) as raised:
        client.chat([{"role": "user", "content": "judge"}], "openai::gpt-6.1-terra")
    assert raised.value.usability == "unfinished" and raised.value.usage["response_finish_reason"] == "max_output_tokens"
    message, usage = client.chat([{"role": "user", "content": "go"}], "openai::gpt-6.1-terra", tools=[_tool()])
    assert usage_reply_usability(usage, message) == "usable" and usage["response_finish_reason"] == "max_output_tokens"


def test_the_real_client_replays_a_turn_exactly_on_its_next_request(monkeypatch):
    """Two ``LLMClient.chat`` turns, not ``input_items`` alone: the second physical body carries the first turn's
    reasoning, phase and call id in order before the tool result; an owner follow-up after the answer replays
    both turns; the same history on another model of the connection projects canonically, no opaque item."""
    client = LLMClient(api_key="k")
    second_reasoning = {**REASONING, "id": "rs_2", "encrypted_content": "OPAQUE-2"}
    captured = _install(monkeypatch, client, [
        _body(REASONING, _message("Reading.", "commentary"), _call()),
        _body(second_reasoning, _message("Done.", "final_answer", ident="msg_2")),
        _body(_message("More.", "final_answer", ident="msg_3"))])
    history = [{"role": "user", "content": "go"}]
    first, _usage = client.chat(history, "openai::gpt-6.1-terra", tools=[_tool()])
    history += [dict(first, role="assistant"), {"role": "tool", "tool_call_id": "call_1", "content": "file body"}]
    answer, _usage = client.chat(history, "openai::gpt-6.1-terra", tools=[_tool()])
    assert captured[1]["input"][1:5] == [REASONING, _message("Reading.", "commentary"), _call(),
                                         {"type": "function_call_output", "call_id": "call_1", "output": "file body"}]
    assert answer[RESPONSES_CONSUMED_KEY]
    history += [dict(answer, role="assistant"), {"role": "user", "content": "and now?"}]
    client.chat(history, "openai::gpt-6.1-terra", tools=[_tool()])
    assert [(item.get("type") or item.get("role"), item.get("phase")) for item in captured[2]["input"][-3:]] == [
        ("reasoning", None), ("message", "final_answer"), ("user", None)]
    other = _install(monkeypatch, client, [_body(_message("Sol.", "final_answer", ident="msg_4"))],
                     target=_target(resolved_model="gpt-6.1-sol", usage_model="openai/gpt-6.1-sol"))
    client.chat(history, "openai::gpt-6.1-sol", tools=[_tool()])
    assert "OPAQUE" not in json.dumps(other[0]["input"]) and all("id" not in item for item in other[0]["input"])


class _Wire:
    status_code = 200

    def __init__(self, raw):
        self.raw, self.headers = raw, {}

    def iter_bytes(self):
        for offset in range(0, len(self.raw), 7):  # splits across frames and UTF-8/JSON boundaries
            yield self.raw[offset:offset + 7]

    def close(self):
        pass


def _sse(*events):
    return b"".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode() for event in events)


@pytest.mark.parametrize("ending, public", [
    pytest.param("failed-snapshot", False, id="failed-snapshot-private"),
    pytest.param("failed-snapshot", True, id="failed-snapshot-public"),
    pytest.param("raised-frame", False, id="raised-frame"),
    pytest.param("field-refusal", False, id="field-refusal"),
])
@pytest.mark.parametrize("before, visible, work", [
    pytest.param((), False, False, id="clean-refusal"),
    pytest.param(({"type": "response.output_text.delta", "delta": "partial"},), True, True, id="delta"),
    pytest.param(({"type": "response.in_progress", "response": _body(_message("partial"), status="in_progress", usage=None)},),
                 True, True, id="output-snapshot"),
    pytest.param(({"type": "response.in_progress", "response": _body(status="in_progress", usage=None)},),
                 False, True, id="in-progress-without-output"),
    pytest.param(({"type": "response.queued", "response": _body(status="queued", usage={"input_tokens": 10, "output_tokens": 0})},),
                 False, True, id="usage-without-output"),
    pytest.param(({"type": "response.queued", "response": _body(status="queued", usage=None, total_cost_usd=0.01)},),
                 False, True, id="bill-without-output"),
])
def test_failed_terminal_does_not_erase_stream_work_for_recovery_or_accounts(
    tmp_path, monkeypatch, ending, public, before, visible, work,
):
    import httpx
    from openai import OpenAI

    from ouroboros import usage_accounting as ua
    from ouroboros.failure_classification import confirmed_api_key_refusal
    from ouroboros.llm_observability import SendRefusals
    from ouroboros.route_health import API_KEY_BILLING, active_connection_refusal, live_connection_revision_key
    from ouroboros.transport_custody import track_physical_attempts
    from tests._shared import saved_settings
    from tests._usage_store_testing import ledger_rows

    model = "openai::fixture"
    raised, field = ending == "raised-frame", ending == "field-refusal"
    error = ({"code": 400, "param": "temperature", "message": "Unsupported parameter: temperature is not supported."}
             if field else {"code": "insufficient_quota", "message": "Fixture credit refusal"})
    terminal = ({"type": "error", **error} if raised else
                {"type": "response.failed", "response": _body(status="failed", error=error, usage=(
                    {"input_tokens": 0, "output_tokens": 0} if ending == "failed-snapshot" else None))})
    # Even a later snapshot that removes the only non-output clue cannot erase it before an error frame.
    replacement = ({"type": "response.queued", "response": _body(status="queued", usage=None)},) if before else ()
    posts = []

    saved_settings(monkeypatch, tmp_path, TOTAL_BUDGET=100, OPENAI_API_KEY="synthetic")
    revision = live_connection_revision_key(model)
    assert revision
    target = _target(resolved_model="fixture", usage_model=model, dispatch_account=revision)
    if not public:
        target["base_url"] = "https://responses.invalid/v1"

    def serve(request):
        assert (request.method, str(request.url)) == ("POST", f"{target['base_url']}/responses")
        posts.append(json.loads(request.content))
        events = (({"type": "response.completed", "response": _body(_message("recovered"))},) if len(posts) > 1
                  else (*before, *replacement, terminal))
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=_sse(*events))

    client = LLMClient(api_key="synthetic")
    monkeypatch.setattr(ua, "_reservation_cost", lambda _: 1.0)
    tracker = SendRefusals(None, tmp_path / "logs", None, {})
    with (track_physical_attempts(tracker), httpx.Client(transport=httpx.MockTransport(serve), trust_env=False) as http,
          ua.usage_scope(ua.UsageScope(drive_root=tmp_path, task_id="response-fixture", root_task_id="response-fixture"))):
        sdk = OpenAI(api_key="synthetic", base_url=target["base_url"], http_client=http, max_retries=0)

        def send():
            return client._create_chat_completion_with_retries(sdk.responses.create, {
                "model": "fixture", "input": [{"role": "user", "content": "go"}], "stream": True,
                **({"temperature": 0.3} if field else {})}, target)

        if raised:
            with pytest.raises(ProviderStreamError) as failure:
                send()
            attempt = failure.value.physical_attempt_capture.attempt_id
            receipt, key_refusal = failure.value.stream_receipt, failure.value
        else:
            result = send()
            if field and not work:  # a real rider: the uncontradicted field rejection repairs and sends once more
                assert len(posts) == 2 and posts[0]["temperature"] == 0.3 and "temperature" not in posts[1]
                assert result.body["status"] == "completed"
                return
            attempt = ua.last_physical_attempt_capture().attempt_id
            assert result.body["output"] == []
            receipt = result.body["_stream_receipt"]
            key_refusal = tracker.api_key_refusal(usage={"ledger_attempt_ids": [attempt]})
    assert len(posts) == 1
    assert receipt["attempt_id"] == attempt and receipt["model_output_received"] is visible
    if not visible:
        assert receipt["refusal_prior_work"] is work
    episode = active_connection_refusal(tmp_path, "openai", current_revision=revision)
    billed_before = bool(before and before[0].get("response", {}).get("total_cost_usd") == .01)
    if billed_before or ending == "failed-snapshot":
        row, = ledger_rows(tmp_path)
        assert row["attempt_id"] == attempt
        # Relocated endpoints require a reported price. Even on the public endpoint, counters on a
        # refusal do not settle a zero if the same send already produced evidence of work.
        amount = .01 if billed_before else 0.0 if public and not work else None
        unresolved = work and amount is None
        assert (row["state"], row.get("cost_usd"), bool(row.get("cost_final"))) == (
            "unresolved" if unresolved else "settled", amount, amount is not None)
        assert ua.usage_projection(tmp_path)["unresolved_upper_bound_usd"] == (1.0 if amount is None else 0.0)
    if work:
        assert episode is None
        if raised:
            assert not confirmed_api_key_refusal(key_refusal, model=model, use_local=False)
        else:
            assert key_refusal is None
    else:
        assert confirmed_api_key_refusal(key_refusal, model=model, use_local=False) == API_KEY_BILLING
        assert (episode["status_code"], episode["code"]) == (None, "insufficient_quota")


_CREATED = {"type": "response.created", "response": {"id": "resp_1", "status": "in_progress", "output": []}}


@pytest.mark.parametrize("ending, amounts, reported, expected", [
    pytest.param("failed", (.01,), {"usage": {"cost": 0}}, None, id="failed-contradicted-zero"),
    pytest.param("failed", (.01, .02), {"usage": {"cost": .03}}, .03, id="failed-cumulative-total"),
    pytest.param("error", (.01,), {"usage": {"cost": 0}}, None, id="raised-contradicted-zero"),
    pytest.param("error", (.01,), {"total_cost_usd": .03}, .03, id="raised-final-envelope"),
    pytest.param("eof", (.01, .02), {}, .02, id="eof-after-replacement"),
    pytest.param("eof", (.02, .01), {}, None, id="eof-conflicting-history"),
    pytest.param("read", (.01,), {}, .01, id="read-error-after-replacement"),
    pytest.param("completed", (0,), {"usage": {"cost": 0}}, 0, id="completed-free"),
    pytest.param("completed", (0,), {"usage": USAGE}, None, id="completed-provisional-zero"),
    pytest.param("incomplete", (0,), {"usage": USAGE}, None, id="output-limit-provisional-zero"),
    pytest.param("eof", (0,), {}, None, id="eof-provisional-zero-before-delta"),
    pytest.param("read", (0,), {}, None, id="read-provisional-zero-before-delta"),
    pytest.param("error", (0,), {}, None, id="raised-provisional-zero-before-delta"),
])
def test_replaced_responses_bill_flows_through_the_actual_client(tmp_path, monkeypatch, ending, amounts, reported, expected):
    import httpx
    from openai import OpenAI

    from ouroboros import usage_accounting as ua
    from tests._shared import saved_settings
    from tests._usage_store_testing import ledger_rows

    saved_settings(monkeypatch, tmp_path, TOTAL_BUDGET=100, OPENAI_API_KEY="synthetic")
    monkeypatch.setattr(ua, "_reservation_cost", lambda _: 1.0)
    model = "openai::fixture"
    route = _target(resolved_model="fixture", usage_model=model, base_url="https://responses.invalid/v1")
    events = [{"type": "response.queued", "response": _body(status="queued", usage={"cost": 0})
               if cost == 0 and expected is None
               else _body(status="queued", usage=None, total_cost_usd=cost)}
              for cost in amounts]
    events.append({"type": "response.queued", "response": _body(status="queued", usage=None)})
    if amounts == (0,):
        events.append({"type": "response.output_text.delta", "delta": "generated after the zero"})
    refusal = {"code": "insufficient_quota", "message": "Fixture credit refusal"}
    if ending == "error":
        events.append({"type": "error", **refusal, **reported})
    elif ending in {"failed", "completed", "incomplete"}:
        items = (_message("ok", status=ending),) if ending != "failed" else ()
        terminal = _body(*items, status=ending, reason="max_output_tokens", usage=None,
                         **({"error": refusal} if not items else {}))
        terminal.update(reported)
        events.append({"type": f"response.{ending}", "response": terminal})
    posts = []

    class BrokenBody(httpx.SyncByteStream):
        def __iter__(self):
            yield _sse(*events)
            raise httpx.ReadError("synthetic disconnection")

    def serve(request):
        assert (request.method, request.url.path) == ("POST", "/v1/responses")
        posts.append(request)
        body = {"stream": BrokenBody()} if ending == "read" else {"content": _sse(*events)}
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, **body)

    client = LLMClient(api_key="synthetic")
    monkeypatch.setattr(client, "_resolve_remote_target", lambda _: {**route, "api_key": "synthetic"})
    with (httpx.Client(transport=httpx.MockTransport(serve), trust_env=False) as http,
          ua.usage_scope(ua.UsageScope(drive_root=tmp_path, task_id="bill-fixture", root_task_id="bill-fixture"))):
        sdk = OpenAI(api_key="synthetic", base_url=route["base_url"], http_client=http, max_retries=0)
        monkeypatch.setattr(client, "_get_remote_client", lambda _: sdk)
        failure_type = {"error": ProviderStreamError, "eof": IncompleteProviderStream, "read": httpx.ReadError}
        kwargs = {"model": model, "messages": [{"role": "user", "content": "go"}], "tools": [_tool()], "stream": True}
        if ending in failure_type:
            with pytest.raises(failure_type[ending]):
                client.chat(**kwargs)
        else:
            _, usage = client.chat(**kwargs)
            assert usage.get("cost") == expected and usage["cost_final"] is (expected is not None)
            assert usage["response_status"] == ending
    row, = ledger_rows(tmp_path)
    assert len(posts) == 1
    assert (row["state"], row.get("cost_usd"), bool(row.get("cost_final"))) == (
        "settled" if expected is not None else "unresolved", expected, expected is not None)
    assert ua.usage_projection(tmp_path)["unresolved_upper_bound_usd"] == (0 if expected is not None else 1)


@pytest.mark.parametrize("before, amount", [
    pytest.param((), None, id="clean-tier-refusal"),
    pytest.param(({"type": "response.output_text.delta", "delta": "partial"},), None, id="earlier-delta"),
    pytest.param(({"type": "response.queued", "response": _body(status="queued", usage={"cost": .03})},),
                 .03, id="earlier-bill"),
])
def test_responses_standard_retry_needs_its_assemblys_no_work(tmp_path, monkeypatch, before, amount):
    import httpx
    from openai import OpenAI

    from ouroboros import usage_accounting as ua
    from tests._shared import saved_settings
    from tests._usage_store_testing import ledger_rows

    saved_settings(monkeypatch, tmp_path, TOTAL_BUDGET=100, OPENAI_API_KEY="synthetic")
    monkeypatch.setattr(ua, "_reservation_cost", lambda _: 1.0)
    client = LLMClient(api_key="synthetic")
    route = _target(resolved_model="fixture", usage_model="openai::fixture", base_url="https://responses.invalid/v1",
                    processing_preference="fast", processing_native_origin="preference")
    kwargs = {"model": "fixture", "input": [{"role": "user", "content": "go"}], "stream": True, "service_tier": "priority"}
    refusal = {"status_code": 400, "code": "unsupported_value", "param": "service_tier"}
    terminal = _body(status="failed", usage=None, error=refusal,
                     _stream_receipt={"refusal_prior_work": not before, "model_output_received": not before})
    posts = []

    def serve(request):
        assert (request.method, request.url.path) == ("POST", "/v1/responses")
        posts.append(json.loads(request.content))
        events = (*before, {"type": "response.failed", "response": terminal}) if len(posts) == 1 else (
            {"type": "response.completed", "response": _body(_message("ok"), usage={"cost": 0})},)
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=_sse(*events))

    def send():
        with httpx.Client(transport=httpx.MockTransport(serve), trust_env=False) as http:
            sdk = OpenAI(api_key="synthetic", base_url=route["base_url"], http_client=http, max_retries=0)
            return client._create_chat_completion_with_retries(sdk.responses.create, kwargs, route)

    with ua.usage_scope(ua.UsageScope(drive_root=tmp_path, task_id="tier-fixture", root_task_id="tier-fixture")):
        if before:
            with pytest.raises(RuntimeError) as denied:
                send()
            assert denied.value.processing_refusal_conflict is True
        else:
            assert send().body["status"] == "completed"
    first, *rest = ledger_rows(tmp_path)
    assert [post["service_tier"] for post in posts] == (["priority"] if before else ["priority", "default"])
    assert (first["state"], first.get("cost_usd"), bool(first.get("cost_final"))) == (
        "unresolved" if before and amount is None else "settled", amount, amount is not None)
    if not before:
        [second] = rest
        assert first["settle_reason"] == "processing_not_started" and second["cost_usd"] == 0


# The typed fields of ``llm_attempt._uncoded_flex_refusal``; the wording is no part of the proof.
UNCODED_FLEX_REFUSAL = {"message": "no", "type": "invalid_request_error", "param": "service_tier", "code": None}


@pytest.mark.parametrize("case", ["clean", "billed", "in-a-stream"])
def test_an_ordinary_turn_repeats_an_uncoded_flex_refusal_once_and_only_an_unbilled_http_400(tmp_path, monkeypatch, case):
    import httpx
    from openai import BadRequestError, OpenAI

    from ouroboros import usage_accounting as ua
    from tests._shared import saved_settings
    from tests._usage_store_testing import ledger_rows

    saved_settings(monkeypatch, tmp_path, TOTAL_BUDGET=100, OPENAI_API_KEY="synthetic")
    monkeypatch.setattr(ua, "_reservation_cost", lambda _: 1.0)
    client, posts = LLMClient(api_key="synthetic"), []
    route = _target(base_url="https://responses.invalid/v1", processing_preference="economy",
                    processing_native_origin="preference")
    kwargs = {"model": MODEL, "input": [{"role": "user", "content": "go"}], "stream": True, "service_tier": "flex"}

    def stream(event, body):
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=_sse(
            {"type": event, "response": body}))

    refused = {
        "clean": httpx.Response(400, json={"error": UNCODED_FLEX_REFUSAL}),
        "billed": httpx.Response(400, json={"error": UNCODED_FLEX_REFUSAL, "usage": {"cost": .02}}),
        "in-a-stream": stream("response.failed", _body(
            status="failed", usage=None, error={**UNCODED_FLEX_REFUSAL, "status_code": 400})),
    }[case]

    def serve(request):
        posts.append(json.loads(request.content))
        return refused if len(posts) == 1 else stream(
            "response.completed", _body(_message("ok"), usage={"cost": 0}))

    with (httpx.Client(transport=httpx.MockTransport(serve), trust_env=False) as http,
          ua.usage_scope(ua.UsageScope(drive_root=tmp_path, task_id="flex-fixture", root_task_id="flex-fixture"))):
        sdk = OpenAI(api_key="synthetic", base_url=route["base_url"], http_client=http, max_retries=0)
        if case == "billed":
            with pytest.raises(BadRequestError):
                client._create_chat_completion_with_retries(sdk.responses.create, kwargs, route)
        else:
            reply = client._create_chat_completion_with_retries(sdk.responses.create, kwargs, route)
            assert reply.body["status"] == ("completed" if case == "clean" else "failed")
    assert [post["service_tier"] for post in posts] == (["flex", "default"] if case == "clean" else ["flex"])
    first, *_rest = ledger_rows(tmp_path)
    assert (first["state"], first["cost_usd"], first.get("settle_reason")) == {
        "clean": ("settled", None, "processing_not_started"),
        "billed": ("settled", .02, None), "in-a-stream": ("settled", None, None)}[case]


def test_an_uncoded_flex_error_reporting_400_inside_http_200_does_not_retry(transport):
    import httpx

    from tests._usage_store_testing import ledger_rows

    root, client, sent = transport
    route = _target(processing_preference="economy", processing_native_origin="preference")
    payload = {"model": MODEL, "input": [{"role": "user", "content": "go"}], "service_tier": "flex"}
    reply = httpx.Response(200, json={"error": {**UNCODED_FLEX_REFUSAL, "status_code": 400}})

    def create(**candidate):
        sent.append(candidate["service_tier"])
        return reply

    assert client._create_chat_completion_with_retries(create, payload, route) is reply
    [attempt] = ledger_rows(root)
    assert sent == ["flex"] and attempt.get("settle_reason") != "processing_not_started"


@pytest.mark.parametrize(("target", "wire"), [
    ({"provider": "openrouter", "api_surface": "chat_completions"}, {}),
    ({"api_surface": "chat_completions"}, {}),
    ({}, {"param": "model"}),  # the answer itself names another field than the decoded error
], ids=["openrouter", "openai-chat", "contradicted"])
def test_an_uncoded_flex_refusal_counts_only_on_openais_responses_and_uncontradicted(target, wire):
    import httpx
    from openai import BadRequestError

    from ouroboros.llm_attempt import ProcessingNotStarted, processing_refusal

    def read(target, wire):
        answer = httpx.Response(400, json={"error": {**UNCODED_FLEX_REFUSAL, **wire}},
                                request=httpx.Request("POST", "https://api.openai.com/v1/responses"))
        error = BadRequestError("refused", response=answer, body=UNCODED_FLEX_REFUSAL)
        return processing_refusal(_target(**target), {"service_tier": "flex"}, error)

    assert isinstance(read({}, {}), ProcessingNotStarted) and isinstance(read(target, wire), BadRequestError)


@pytest.mark.parametrize(("events", "outcome"), [
    ([_CREATED, {"type": "response.output_item.done", "output_index": 0, "item": _call()},
      {"type": "response.completed", "response": _body(_call())}], "tool_calls"),
    ([_CREATED, {"type": "response.output_text.delta", "delta": "Rea"}], IncompleteProviderStream),
    ([_CREATED, {"type": "error", "code": "server_error", "message": "boom"}], ProviderStreamError),
    ([_CREATED, {"type": "response.failed", "response": _body(status="failed", error={"code": "server_error",
                                                                                       "message": "boom"})}], "failed"),
    ([_CREATED, {"type": "response.incomplete", "response": _body(_call(), status="incomplete", reason="content_filter")}],
     "content_filter"),
])
def test_a_streamed_reply_settles_only_on_its_typed_terminal_through_the_real_client(monkeypatch, events, outcome):
    """One physical send each: EOF without a terminal stays an unknown outcome, a provider ``error`` event its own
    stream error, a failed terminal a provider body error, an incomplete one a reply whose calls never run."""
    client = LLMClient(api_key="k")
    captured = _install(monkeypatch, client, [])
    remote = SimpleNamespace(responses=SimpleNamespace(create=lambda **kwargs: (
        captured.append(kwargs), SimpleNamespace(response=_Wire(_sse(*events))))[1]))
    monkeypatch.setattr(client, "_get_remote_client", lambda _target: remote)
    monkeypatch.setattr(client, "_make_no_proxy_client", lambda *_a, **_k: (remote, SimpleNamespace(close=lambda: None)))
    if isinstance(outcome, type):
        with pytest.raises(outcome):
            client.chat([{"role": "user", "content": "go"}], "openai::gpt-6.1-terra", tools=[_tool()], stream=True)
    else:
        message, usage = client.chat([{"role": "user", "content": "go"}], "openai::gpt-6.1-terra", tools=[_tool()],
                                     stream=True)
        assert usage.get("response_finish_reason") == outcome or usage["response_status"] == outcome
        assert bool(message.get("tool_calls")) is (outcome == "tool_calls")
    assert len(captured) == 1 and captured[0]["stream"] is True


def test_vision_query_call_site_refuses_an_intermediate_reply(monkeypatch):
    client = LLMClient(api_key="k")
    _install(monkeypatch, client, [_body(_message("Let me zoom in first.", "commentary"))])
    monkeypatch.setattr("ouroboros.vision_routing.prepare_messages_for_send", lambda messages, **_k: messages)
    with pytest.raises(UnusableReplyError):
        client.vision_query("what is shown?", [], model="openai::gpt-6.1-terra")


def test_tool_loop_call_returns_commentary_for_its_owner_to_continue(monkeypatch):
    client = LLMClient(api_key="k")
    captured = _install(monkeypatch, client, [_body(REASONING, _message("Checking.", "commentary"))])
    message, usage = client.chat([{"role": "user", "content": "go"}], "openai::gpt-6.1-terra", tools=[_tool()])
    assert usage_reply_usability(usage, message) == "intermediate"
    assert captured[0]["store"] is False and captured[0]["tools"][0]["strict"] is False


def test_effort_value_refusal_repairs_on_the_same_route_without_stripping(monkeypatch):
    class _Refusal(Exception):
        status_code = 400
        code = "unsupported_value"
        param = "reasoning.effort"

        def __init__(self):
            message = ("Unsupported value: 'reasoning.effort' does not support 'xhigh' with this model. "
                       "Supported values are: 'low', 'medium', and 'high'.")
            super().__init__(message)
            self.body = {"error": {"code": self.code, "param": self.param, "message": message,
                                   "type": "invalid_request_error"}}

    client = LLMClient(api_key="k")
    captured = _install(monkeypatch, client, [_Refusal(), _body(_message("Answer.", "final_answer"))])
    message, usage = client.chat([{"role": "user", "content": "go"}], "openai::gpt-6.1-terra", tools=[_tool()],
                                 reasoning_effort="xhigh")
    assert [request["reasoning"] for request in captured] == [{"effort": "xhigh"}, {"effort": "high"}]
    assert captured[0]["input"] == captured[1]["input"]  # nothing replayed was stripped
    assert usage["request_wire"]["requested_effort"] == "xhigh" and usage["request_wire"]["applied_effort"] == "high"
    assert message["content"] == "Answer."


def test_an_invalid_api_surface_refuses_before_any_send():
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.llm_routing import resolve_target

    with pytest.raises(ConnectionUnavailable) as refused:
        resolve_target("openai::gpt-6.1-terra", {"OPENAI_API_KEY": "sk-test", "OPENAI_API_SURFACE": "auto"})
    assert refused.value.reason == "invalid_api_surface"
    assert resolve_target("openai::gpt-5.6-terra", {"OPENAI_API_KEY": "sk-test"})["api_surface"] == "chat_completions"
    named = resolve_target("openai@work::gpt-6.1-terra", {"OUROBOROS_CONNECTIONS": [
        {"kind": "openai", "name": "work", "api_key": "sk-w", "api_surface": "Responses"}]})
    assert named["api_surface"] == "responses"


@pytest.mark.parametrize(("surface", "reply", "ok"), [
    ("responses", {"status": "completed", "output": [_call(name="provider_test", arguments='{"ok":true}')]}, True),
    ("responses", {"status": "completed", "output": [_message("OK")]}, False),
    ("chat_completions", {"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "content": None,
     "tool_calls": [{"id": "c", "type": "custom", "custom": {"name": "provider_test", "input": '{"ok":true}'}}]}}]},
     True),
    ("chat_completions", {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}]}, False),
])
def test_provider_test_exercises_a_function_call_through_the_selected_api(monkeypatch, surface, reply, ok):
    from ouroboros import llm_probe

    sent = []

    class _Remote:
        def with_options(self, **_kwargs):
            return self

        def __getattr__(self, name):
            endpoint = SimpleNamespace(create=lambda **payload: (sent.append((name, payload)), reply)[1])
            return SimpleNamespace(create=endpoint.create, completions=endpoint)

    monkeypatch.setattr(LLMClient, "_new_remote_client", staticmethod(lambda _target: _Remote()))
    monkeypatch.setattr(llm_probe, "accounted_one_shot", lambda _target, candidate, send, **_k: send(candidate))
    result = LLMClient().probe_provider_readiness(
        "openai::gpt-6.1-terra", settings={"OPENAI_API_KEY": "sk-test", "OPENAI_API_SURFACE": surface})
    assert result["ok"] is ok and (ok or result["error"] == "No function call returned")
    [(endpoint, payload)] = sent
    assert endpoint == ("responses" if surface == "responses" else "chat")
    assert payload["tool_choice"] == "required" and payload["tools"]  # never a text-only "Reply OK"
    budget = payload.get("max_output_tokens") or payload.get("max_completion_tokens")
    assert budget >= 1024


def test_the_public_call_sends_responses_and_keeps_the_one_shot_rule(tmp_path, monkeypatch):
    """A real attempt through the usage ledger, the exact items retained, and a tool-less intermediate reply refused
    before any caller parses it."""
    from ouroboros.usage_accounting import UsageScope, usage_scope

    client = LLMClient(api_key="k")
    captured, replies = [], [_body(REASONING, _message("Reading.", "commentary"), _call()),
                             _body(_message("Plan first.", "commentary"))]

    def create(**kwargs):
        captured.append(kwargs)
        return _Response(replies.pop(0))

    def ask(**options):
        return client.chat(messages=[{"role": "user", "content": "go"}], model="openai::gpt-6.1-terra", **options)

    remote = SimpleNamespace(responses=SimpleNamespace(create=create))
    monkeypatch.setattr(client, "_resolve_remote_target", lambda _model: _target())
    monkeypatch.setattr(client, "_get_remote_client", lambda _target: remote)
    with usage_scope(UsageScope(drive_root=tmp_path, task_id="public-responses")):
        message, usage = ask(tools=[_tool()])
        with pytest.raises(UnusableReplyError):
            ask()
    assert captured[0]["store"] is False and "messages" not in captured[0]
    assert message["tool_calls"][0]["id"] == "call_1" and RESPONSES_RECEIPT_KEY in message
    assert len(usage["ledger_attempt_ids"]) == 1 and usage["response_status"] == "completed"


def test_fallback_assistant_items_normalize_malformed_arguments_without_touching_valid_json():
    """Fallback Responses history projection normalizes malformed/NaN/non-dict function_call arguments
    to strict JSON objects while keeping valid JSON objects byte-identical."""
    from ouroboros.openai_responses import _assistant_items

    valid_raw = '{"b": 1,  "a": 2}'
    items = _assistant_items({
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "f", "arguments": valid_raw}},
            {"id": "c2", "type": "function", "function": {"name": "f", "arguments": '{"cut": 1'}},
            {"id": "c3", "type": "function", "function": {"name": "f", "arguments": '{"x": NaN}'}},
            {"id": "c4", "type": "function", "function": {"name": "f", "arguments": "[1, 2]"}},
        ],
    })
    args = [item["arguments"] for item in items if item.get("type") == "function_call"]
    assert args[0] == valid_raw
    assert json.loads(args[1]) == {"raw": '{"cut": 1'}
    assert json.loads(args[2]) == {"raw": '{"x": NaN}'}
    assert json.loads(args[3]) == {"value": [1, 2]}


class _EffortRefusal(Exception):
    """SYNTHETIC: the same shape as the effort refusal above, a typed value refusal of ``reasoning.effort``."""
    status_code, code, param = 400, "unsupported_value", "reasoning.effort"

    def __init__(self):
        message = ("Unsupported value: 'reasoning.effort' does not support 'xhigh' with this model. "
                   "Supported values are: 'low', 'medium', and 'high'.")
        super().__init__(message)
        self.body = {"error": {"code": self.code, "param": self.param, "message": message,
                               "type": "invalid_request_error"}}


@pytest.mark.parametrize(("reply", "learned"), [
    pytest.param(lambda: _body(_message('{"safe": true}', "final_answer")), True, id="final-answer"),
    pytest.param(lambda: _body(_message('{"safe": true}', "commentary")), False, id="commentary"),
    pytest.param(lambda: _body(_message('{"safe": true}', status="incomplete"), status="incomplete",
                               reason="max_output_tokens"), False, id="output-cut"),
])
def test_a_repaired_tool_less_reply_teaches_its_tier_only_when_the_call_can_use_it(monkeypatch, tmp_path, reply,
                                                                                    learned):
    """The one-shot rule (``llm._one_shot_result``) also decides wire learning: a repaired send whose tool-less reply
    is commentary or an output cut reaches the caller as ``UnusableReplyError`` and proves no compatibility, so the
    next call asks for the requested tier again; a final answer teaches the repaired tier."""
    from ouroboros import request_wire_contract

    monkeypatch.setattr(request_wire_contract, "canonical_wire_evidence_root", lambda: tmp_path)
    client = LLMClient(api_key="k")
    captured = _install(monkeypatch, client, [_EffortRefusal(), reply(), _body(_message("Next.", "final_answer"))])
    call = dict(messages=[{"role": "user", "content": "judge"}], model="openai::gpt-6.1-terra", reasoning_effort="xhigh")
    if learned:
        client.chat(**call)
    else:
        with pytest.raises(UnusableReplyError):
            client.chat(**call)
    client.chat(**call)
    assert [request["reasoning"] for request in captured] == [
        {"effort": "xhigh"}, {"effort": "high"}, {"effort": "high" if learned else "xhigh"}]


@pytest.mark.parametrize(("reply", "learned"), [
    pytest.param(lambda: _body(_message("Done.", "final_answer")), True, id="final-answer"),
    pytest.param(lambda: _body(_call()), True, id="completed-tool-call"),
    pytest.param(lambda: _body(_message("Reading.", "commentary")), True, id="commentary"),
    pytest.param(lambda: _body(_message("Half", status="incomplete"), status="incomplete",
                               reason="max_output_tokens"), False, id="output-cut"),
    pytest.param(lambda: _body(_call(status="incomplete"), status="incomplete", reason="max_output_tokens"), False,
                 id="output-cut-tool-call"),
])
def test_a_repaired_reply_with_tools_teaches_its_tier_only_when_finished(monkeypatch, tmp_path, reply, learned):
    """With tools the caller (Main) continues commentary and resumes an output cut itself, so the call still returns,
    but only a finished reply proves the repaired tier: an output cut, tool call or not, teaches nothing and the
    next call asks for the requested tier again (``finalize_wire_response``)."""
    from ouroboros import request_wire_contract

    monkeypatch.setattr(request_wire_contract, "canonical_wire_evidence_root", lambda: tmp_path)
    client = LLMClient(api_key="k")
    captured = _install(monkeypatch, client, [_EffortRefusal(), reply(), _body(_message("Next.", "final_answer"))])
    call = dict(messages=[{"role": "user", "content": "go"}], model="openai::gpt-6.1-terra", reasoning_effort="xhigh",
                tools=[_tool()])
    client.chat(**call)
    client.chat(**call)
    assert [request["reasoning"] for request in captured] == [
        {"effort": "xhigh"}, {"effort": "high"}, {"effort": "high" if learned else "xhigh"}]
