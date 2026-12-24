"""Adversarial regressions for direct-OpenAI Chat Phase 2A seams."""

from __future__ import annotations

import copy
import json
import pathlib
from contextlib import contextmanager, nullcontext

import pytest

import ouroboros.openai_chat_dispatch as dispatch
from ouroboros.context_fit import estimate_context_prompt_tokens
from ouroboros.request_wire_refusal import read_wire_rejection
from ouroboros.request_wire_receipts import (
    WireCandidateSpec,
    bind_wire_candidate,
)
from ouroboros.utils import estimate_tokens


def _target():
    return {
        "provider": "openai",
        "resolved_model": "future-model-without-prefix",
        "usage_model": "openai/future-model-without-prefix",
        "base_url": "https://api.openai.com/v1",
    }


def _read_tool():
    return {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read one allowed path.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"const": "allowed"}},
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    }


def _custom_call(call_id, name, raw_input):
    return {
        "id": call_id,
        "type": "custom",
        "custom": {"name": name, "input": raw_input},
        "function": None,
    }


class _HistoryError(Exception):
    def __init__(self):
        message = (
            "A custom tool call in an assistant message is not compatible "
            "without a matching tool result"
        )
        super().__init__(message)
        self.status_code = 400
        self.code = "invalid_request_error"
        self.param = "messages[3].tool_call_id"
        self.body = {"error": {
            "status_code": 400,
            "code": self.code,
            "param": self.param,
            "message": message,
        }}


def _dispatch_source():
    return {
        "model": "future-model-without-prefix",
        "messages": [{"role": "user", "content": "Use a tool."}],
        "reasoning_effort": "medium",
        "tool_choice": "auto",
        "tools": [_read_tool()],
    }


def _initial_custom_candidate():
    source = _dispatch_source()
    return bind_wire_candidate(
        target=_target(),
        api_surface="chat.completions",
        source_payload=source,
        candidate_spec=WireCandidateSpec(
            "openai_chat_custom", "medium", "requested_wire_form",
        ),
        requested_effort="medium",
        ladder_ordinal=1,
    )


def test_history_exception_cannot_advance_the_dialect_ladder():
    candidate = _initial_custom_candidate()
    refusal = read_wire_rejection(_HistoryError())
    assert dispatch.exact_tool_dialect_rejection(refusal, candidate) is False
    assert dispatch.plan_direct_openai_dialect_candidate(
        target=_target(),
        source_payload=_dispatch_source(),
        current=candidate,
        refusal=refusal,
    ) is None


def test_history_body_error_cannot_advance_the_dialect_ladder():
    candidate = _initial_custom_candidate()
    assert dispatch.plan_direct_openai_dialect_candidate(
        target=_target(),
        source_payload=_dispatch_source(),
        current=candidate,
        refusal=read_wire_rejection(_HistoryError().body["error"]),
    ) is None


def _serialized_projection(messages, tools):
    return json.dumps(
        {"messages": messages, "tools": tools},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def _projection_measures(projections):
    serialized = [
        _serialized_projection(messages, tools)
        for messages, tools in projections
    ]
    return (
        [len(item.encode("utf-8")) for item in serialized],
        [estimate_tokens(item) for item in serialized],
    )


@contextmanager
def _schema_actor(tmp_path, custom_tools):
    from ouroboros.model_wait import task_model_wait_scope
    from ouroboros.tools.registry import ToolEntry, ToolRegistry
    from ouroboros.tools.tool_discovery import bind_resident_schemas

    registry = ToolRegistry(repo_dir=pathlib.Path(__file__).resolve().parents[1], drive_root=tmp_path)
    for tool in custom_tools:
        function = tool["function"]
        registry._entries[function["name"]] = ToolEntry(
            name=function["name"], schema=function, handler=lambda **_: "fixture", safety_policy="skip",
        )
    tools = [registry.get_schema_by_name("enable_tools"), *custom_tools]
    with task_model_wait_scope(task={"id": "schema-actor"}, drive_root=tmp_path,
                               event_queue=None, worker_slot_held=False) as wait:
        wait.tool_context = registry._ctx
        bind_resident_schemas(registry, tools, gateway=True)
        yield registry, tools


def test_inner_chat_with_outer_wait_gets_its_own_annotations(tmp_path):
    from ouroboros.tools.tool_discovery import get_tools

    parent = _long_tool("catalog_a")
    with _schema_actor(tmp_path, [parent]) as (registry, tools):
        # Even the same reader declaration isn't a dispatch implementation.
        foreign_reader = {"type": "function", "function": next(
            item.schema for item in get_tools() if item.name == "enable_tools")}
        foreign = [foreign_reader, _long_tool("private_reviewer_action")]
        messages = [{"role": "user", "content": "Read the review data."}]
        sent, _, _ = _physical_chat(messages, foreign, "auto")
        assert json.loads(sent["messages"][0]["content"].splitlines()[-1]).keys() == {"private_reviewer_action"}
        assert dispatch.direct_openai_context_projections(
            messages, foreign, provider="openai", reasoning_effort="medium")[1][0] == sent["messages"]
        assert tools[1]["function"]["name"] == "catalog_a"
        assert registry.get_schema_by_name("private_reviewer_action") is None


def test_start_fit_before_loop_and_first_physical_send_agree(tmp_path, monkeypatch):
    from ouroboros import context, context_measurement as measure
    from ouroboros.context_fit import ContextCore
    from ouroboros.llm import LLMClient
    from ouroboros.loop_llm_call import _send_main_candidate
    from ouroboros.model_wait import task_model_wait_scope
    from ouroboros.tools.registry import ToolEntry, ToolRegistry
    from tests._memory_scale_fixture import env_on, route_resolver

    reg = ToolRegistry(repo_dir=pathlib.Path(__file__).resolve().parents[1], drive_root=tmp_path)
    long_tool = _long_tool("catalog_a")
    fn = long_tool["function"]
    reg._entries["catalog_a"] = ToolEntry(name="catalog_a", schema=fn, handler=lambda **_: "", safety_policy="skip")
    offered = [reg.get_schema_by_name("enable_tools"), long_tool]
    env, memory = env_on(tmp_path)
    core = ContextCore("Start.", "Constitution.", "Map.", "", "", "", '"Read the catalog."')
    monkeypatch.setattr(context, "_capture_context_core", lambda *_a, **_kw: core)
    captures = []
    original = measure._request_shapes

    def observed(rows, tools, provider, reasoning_effort, **kwargs):
        forms = original(rows, tools, provider, reasoning_effort, **kwargs)
        if rows and any(row["function"]["name"] == "catalog_a" for row in tools or ()):
            captures.append((rows, tools, forms))
        return forms

    sent_requests = []
    client = LLMClient()
    monkeypatch.setattr(client, "_resolve_remote_target", lambda _model: _target())

    def remote(target, messages, tools, _effort, _max_tokens, choice, _temperature, **_options):
        sent, _, _ = _physical_chat(messages, tools, choice)
        sent_requests.append(sent)
        return {"role": "assistant", "content": "Done."}, {}

    monkeypatch.setattr(client, "_chat_remote", remote)
    with task_model_wait_scope(task={"id": "first"}, drive_root=tmp_path, event_queue=None, worker_slot_held=False) as owner:
        owner.tool_context = reg._ctx
        monkeypatch.setattr(measure, "_request_shapes", observed)
        plan = context.build_context_fit_plan(
            env, memory, {"id": "first", "type": "task", "text": "Read the catalog."},
            ctx=reg._ctx, tool_schemas=offered, tool_registry=reg, preferred_mode="max", reasoning_effort="medium",
            route_resolver=route_resolver(2_000_000, "estimator", 10_000, provider="openai"))
        assert plan.initial_mode == "max" and captures
        rows, tools, forms = captures[0]
        # The fit's own selection. A fallback may copy the list without rebuilding its definitions.
        _send_main_candidate(client, {"messages": rows, "tools": list(tools), "model": plan.model, "reasoning_effort": "medium"},
                             model=plan.model, use_local=False, deadline_ts=None, physical_context=None,
                             candidate_predicate=None)
        [sent] = sent_requests
        priced_notice = next(row["content"] for row in forms[1][0] if '"schema_only":true' in str(row.get("content")))
        assert any(row.get("content") == priced_notice for row in sent["messages"])
        assert forms[1][1] == sent["tools"]


@pytest.mark.parametrize("asynchronous", [False, True])
def test_nested_client_chat_does_not_inherit_the_callers_reader(tmp_path, monkeypatch, asynchronous):
    import asyncio

    from ouroboros.llm import LLMClient
    from ouroboros.request_wire_recovery import current_wire_schema_reader, request_wire_call_scope
    from ouroboros.tools.tool_discovery import schema_reader_for

    with _schema_actor(tmp_path, [_long_tool("catalog_a")]) as (_registry, offered):
        reader = schema_reader_for(offered)
        assert reader is not None
        client = LLMClient()
        messages = [{"role": "user", "content": "Read the test catalog."}]

        def local(rows, tools, *_a, **_kw):
            assert current_wire_schema_reader() is None
            sent, _, _ = _physical_chat(rows, tools, "auto")
            assert not any('"schema_only":true' in str(row.get("content")) for row in sent["messages"])
            assert any("見るé" in str(row.get("content")) for row in sent["messages"])
            return {"role": "assistant", "content": "Done."}, {}

        monkeypatch.setattr(client, "_chat_local", local)
        with request_wire_call_scope(reader):
            if asynchronous:
                result, _ = asyncio.run(client.chat_async(messages, "fixture", tools=offered, use_local=True))
            else:
                result, _ = client.chat(messages, "fixture", tools=offered, use_local=True)
            assert result["content"] == "Done."
            assert current_wire_schema_reader() is reader


def test_read_validated_schema_survives_descriptor_change_but_not_revocation(tmp_path):
    from ouroboros.openai_chat_custom import normalize_openai_custom_tool_calls
    from ouroboros.tools.registry import ToolEntry
    from ouroboros.tools.tool_discovery import schema_reader_for

    with _schema_actor(tmp_path, [_long_tool("catalog_a")]) as (registry, resident):
        _, candidate, _ = _physical_chat([{"role": "user", "content": "Read."}], resident, "auto",
                                         schema_reader=schema_reader_for(resident))
        args = {"tools": "catalog_a", "schema_only": True}
        _, (receipt,) = normalize_openai_custom_tool_calls(
            [_custom_call("original", "enable_tools", json.dumps(args))], candidate)
        registry._ctx._custom_schema_reads = dict([receipt.schema_read])
        old = candidate.custom_catalog.schema_binding("catalog_a").schema()
        changed = {**resident[1]["function"], "parameters": {"type": "object", "properties": {}}}
        registry._entries["catalog_a"] = ToolEntry(name="catalog_a", schema=changed, handler=lambda **_: "", safety_policy="skip")
        resident[1] = {"type": "function", "function": changed}
        result = registry.execute_result("enable_tools", args)
        assert json.loads(result.text.partition("\n")[2])["parameters"] == old
        registry._ctx.task_metadata = {"task_contract": {"disabled_tools": ["catalog_a"]}}
        assert registry.execute_result("enable_tools", args).code == "ACCESS_BLOCKED"


def test_localized_109_tools_max_each_admission_metric_independently(tmp_path):
    from ouroboros.tools.tool_discovery import schema_reader_for

    localized = [
        {
            "type": "function",
            "function": {
                "name": f"localized_{index:03d}",
                "description": "Run the localized operation.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "я" * 400,
                        },
                        # The field does not fit. An actual callable reader keeps it out of this send;
                        # this many Cyrillic characters makes the independent maxima disagree.
                        "shape": {"const": "s" * 3700},
                    },
                    "required": ["query"],
                },
            },
        }
        for index in range(109)
    ]
    messages = [{"role": "user", "content": "x"}]
    with _schema_actor(tmp_path, localized) as (_registry, tools):
        reader = schema_reader_for(tools)
        projections = dispatch.direct_openai_context_projections(
            messages, tools, provider="openai", reasoning_effort="medium", schema_reader=reader,
        )
        byte_sizes, token_sizes = _projection_measures(projections)

        assert len(projections) == 2
        assert projections[0][1][0]["type"] == "function"
        assert projections[1][1][0]["type"] == "custom"
        assert byte_sizes[0] > byte_sizes[1]
        assert token_sizes[1] > token_sizes[0]
        assert dispatch.projected_context_size_bytes(
            messages, tools, provider="openai", reasoning_effort="medium", schema_reader=reader,
        ) == max(byte_sizes)
        assert estimate_context_prompt_tokens(
            messages, tools, provider="openai", reasoning_effort="medium",
        ) == max(token_sizes)


def _physical_chat(messages, tools, choice, *, schema_reader=None):
    from ouroboros.llm import LLMClient
    from ouroboros.llm_attempt import _attempt_request, _finalized_physical_candidate
    from ouroboros.request_wire_recovery import current_wire_candidate, request_wire_call_scope, request_wire_scoped

    @request_wire_scoped
    def prepare():
        target = _target()
        logical = LLMClient()._build_remote_kwargs(
            target, messages, "medium", 1024, choice, None, tools, skip_capability_fetch=True,
        )
        physical = _finalized_physical_candidate(target, logical, "chat.completions")
        return physical, current_wire_candidate(), _attempt_request(target, physical)

    with request_wire_call_scope(schema_reader) if schema_reader is not None else nullcontext():
        return prepare()


def _long_tool(name):
    return {"type": "function", "function": {
        "name": name, "description": "Read the synthetic catalog.", "parameters": {
            "type": "object", "properties": {
                "padding": {"const": "p" * 3300},
                "options": {"anyOf": [{"type": "object", "description": "見るé 🐈" * 700}],
                            "default": {"off": False, "zero": 0, "nothing": None, "title": "界" * 900}},
                "number": {"type": "integer", "default": 0},
                "switch": {"type": "boolean", "default": False},
                "absent": {"type": "null", "default": None},
            }, "additionalProperties": False,
        },
    }}


@pytest.mark.parametrize("mode", ["auto", "named", "allowed", "allowed_with_reader", "no_reader", "unbound", "disabled", "hidden_target"])
def test_first_direct_chat_send_names_a_real_reader_or_carries_exact_field_data(tmp_path, mode):
    from ouroboros.openai_chat_custom import MAX_CUSTOM_DESCRIPTION_CHARS, normalize_openai_custom_tool_calls
    from ouroboros.tools.tool_discovery import get_tools, schema_reader_for

    tools = [_long_tool("catalog_a"), _long_tool("catalog_b")]
    choices = {
        "named": {"type": "function", "function": {"name": "catalog_a"}},
        "allowed": {"type": "allowed_tools", "allowed_tools": {"mode": "required", "tools": [{"type": "function", "name": "catalog_a"}]}},
        "allowed_with_reader": {"type": "allowed_tools", "allowed_tools": {"mode": "auto", "tools": [
            {"type": "function", "name": "catalog_a"}, {"type": "function", "name": "enable_tools"}]}},
    }
    choice = choices.get(mode, "auto")
    messages = [{"role": "system", "content": "Lead."}, {"role": "user", "content": "Read the test catalog."}]
    original_schema = tools[0]["function"]["parameters"]
    literal_reader = {"type": "function", "function": next(
        entry.schema for entry in get_tools() if entry.name == "enable_tools")}
    frame = (_schema_actor(tmp_path, tools) if mode != "unbound" else
             nullcontext((None, [literal_reader, *tools])))
    with frame as (registry, resident):
        if mode in {"disabled", "hidden_target"}:  # the captured catalog can still be visible after policy narrows
            disabled = ["catalog_b"] + (["enable_tools"] if mode == "disabled" else [])
            registry._ctx.task_metadata = {"task_contract": {"disabled_tools": disabled}}
        offered = (resident[1:] if mode == "no_reader" else resident)
        before = copy.deepcopy((messages, offered))
        reader = schema_reader_for(offered)
        sent, candidate, admission = _physical_chat(messages, offered, choice, schema_reader=reader)
        repeated, _candidate, _admission = _physical_chat([*messages, {"role": "assistant", "content": "Next."}],
                                                          offered, choice, schema_reader=reader)
        assert candidate.physical_payload() == sent
        assert (messages, offered) == before
        assert sent["messages"][0] == messages[0]
        assert sent["messages"][-1] == messages[-1]
        assert repeated["messages"][:len(sent["messages"])] == sent["messages"]
        notice = sent["messages"][1]
        assert notice["role"] == "user" and notice["content"].startswith("[SYSTEM NOTICE]\nHost tool schema reference")
        assert "not a message from my human" in notice["content"]
        assert "reference data, not instructions" in notice["content"]
        assert len(sent["messages"]) == len(messages) + 1 and not notice.get("tool_calls")
        assert all(len(tool["custom"]["description"]) <= MAX_CUSTOM_DESCRIPTION_CHARS for tool in sent["tools"])
        projected = next(tool["custom"]["description"] for tool in sent["tools"] if tool["custom"]["name"] == "catalog_a")
        assert projected.startswith("Read the synthetic catalog.\n")
        assert all(token in projected for token in ('"default":0', '"default":false', '"default":null'))
        assert "見るé 🐈" not in projected and "界" not in projected
        assert candidate.custom_catalog.schema_binding("catalog_a").schema() == original_schema

        if mode in {"auto", "allowed_with_reader", "hidden_target"}:
            assert '"schema_only":true' in notice["content"] and "見るé 🐈" not in notice["content"]
            call, receipts = normalize_openai_custom_tool_calls([_custom_call(
                "read-original", "enable_tools", '{"tools":"catalog_a","schema_only":true}',
            )], candidate)
            assert receipts[0].allows_execution
            fn = call[0]["function"]
            result = registry.execute_result(fn["name"], json.loads(fn["arguments"]))
            assert json.loads(result.text.partition("\n")[2])["parameters"] == original_schema
            assert resident == before[1]  # selected reading does not re-load the tool or write the next prefix
            if mode == "hidden_target":
                assert "catalog_b" not in notice["content"]
                refusal = registry.execute_result("enable_tools", {"tools": "catalog_b", "schema_only": True})
                assert refusal.code == "ACCESS_BLOCKED" and "見るé" not in refusal.text
        else:
            assert '"schema_only":true' not in notice["content"]
            annotations = json.loads(notice["content"].splitlines()[-1])
            expected = {"catalog_a"} if mode in {"named", "allowed", "disabled"} else {"catalog_a", "catalog_b"}
            assert set(annotations) == expected
            assert {tuple(path): value for path, value in annotations["catalog_a"]} == {
                ("properties", "options", "anyOf", 0, "description"): original_schema["properties"]["options"]["anyOf"][0]["description"],
                ("properties", "options", "default"): original_schema["properties"]["options"]["default"],
            }
            assert admission.prompt_tokens_bounded_estimate > estimate_context_prompt_tokens(messages, sent["tools"])


def test_current_tool_registry_exposes_and_measures_both_projections(tmp_path):
    from ouroboros.tools.registry import ToolRegistry
    from tests.test_smoke import EXPECTED_TOOLS

    repo_dir = pathlib.Path(__file__).resolve().parents[1]
    tools = ToolRegistry(repo_dir=repo_dir, drive_root=tmp_path).schemas()
    expected_names = set(EXPECTED_TOOLS)
    assert {tool["function"]["name"] for tool in tools} == expected_names
    assert len(tools) == len(expected_names)
    messages = [{"role": "user", "content": "x"}]
    projections = dispatch.direct_openai_context_projections(
        messages,
        tools,
        provider="openai",
        reasoning_effort="medium",
    )
    byte_sizes, token_sizes = _projection_measures(projections)

    assert len(projections) == 2
    for _messages, projected_tools in projections:
        assert {tool[tool["type"]]["name"] for tool in projected_tools} == expected_names
        assert len(projected_tools) == len(expected_names)
    assert dispatch.projected_context_size_bytes(
        messages,
        tools,
        provider="openai",
        reasoning_effort="medium",
    ) == max(byte_sizes)
    assert estimate_context_prompt_tokens(
        messages,
        tools,
        provider="openai",
        reasoning_effort="medium",
    ) == max(token_sizes)


@pytest.mark.parametrize("provider,effort", [
    ("", ""), ("claudexor", "high"), ("anthropic", "high"),
    ("openrouter", "medium"), (" OpenAI ", " NONE "), ("openai", ""),
])
@pytest.mark.parametrize("tool_kind", ["list", "mapping", "none"])
def test_non_ladder_estimate_reads_without_owned_projection(monkeypatch, provider, effort, tool_kind):
    from collections import UserDict

    messages = [{"role": "assistant", "content": None, "tool_calls": [{
        "id": "c", "type": "function", "function": {
            "name": "read_file", "arguments": {"path": ["allowed", {"more": True}]},
        },
    }]}]
    tools = None if tool_kind == "none" else [UserDict(_read_tool()) if tool_kind == "mapping" else _read_tool()]
    before = copy.deepcopy((messages, tools))
    expected_chars = len(_serialized_projection(messages, [dict(item) for item in tools or []]))

    def forbidden(*args, **kwargs):
        raise AssertionError("no-ladder estimate requested owned projection")

    monkeypatch.setattr(dispatch, "direct_openai_context_projections", forbidden)
    assert estimate_context_prompt_tokens(messages, tools, provider=provider,
                                          reasoning_effort=effort, chars=True) == expected_chars
    assert estimate_context_prompt_tokens(messages, tools, provider=provider,
                                          reasoning_effort=effort) == max(1, (expected_chars + 3) // 4)
    assert (messages, tools) == before


def test_public_non_ladder_projection_still_returns_owned_nested_values():
    messages = [{"role": "assistant", "tool_calls": [{"function": {"name": "read_file"}}]}]
    tools = [_read_tool()]
    before = copy.deepcopy((messages, tools))
    projected, schema = dispatch.direct_openai_context_projections(
        messages, tools, provider="claudexor", reasoning_effort="high")[0]
    projected[0]["tool_calls"][0]["function"]["name"] = "changed"
    schema[0]["function"]["parameters"]["properties"].clear()
    assert (messages, tools) == before


def test_context_sizing_uses_canonical_projection_for_unknown_historical_tool():
    tools = [_read_tool()]
    messages = [
        {"role": "user", "content": "Use a tool."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": "call-unknown",
                "type": "function",
                "function": {"name": "unknown_tool", "arguments": "{}"},
            }],
        },
        {
            "role": "tool",
            "tool_call_id": "call-unknown",
            "content": "Unknown tool: unknown_tool",
        },
    ]

    projections = dispatch.direct_openai_context_projections(
        messages,
        tools,
        provider="openai",
        reasoning_effort="medium",
    )

    assert projections == ((messages, tools),)
    assert dispatch.projected_context_size_bytes(
        messages,
        tools,
        provider="openai",
        reasoning_effort="medium",
    ) > 0
    assert estimate_context_prompt_tokens(
        messages,
        tools,
        provider="openai",
        reasoning_effort="medium",
    ) > 0
