"""Direct-OpenAI Chat custom physical-send and consumer contracts."""

from __future__ import annotations

import asyncio
import contextlib
import copy
from types import SimpleNamespace

import pytest

import ouroboros.llm_fallback as llm_fallback
import ouroboros.openai_chat_dispatch as dispatch
from ouroboros.context_fit import estimate_context_prompt_tokens
from ouroboros.llm import LLMClient
from ouroboros.loop_tool_execution import (
    StatefulToolExecutor,
    _execute_single_tool,
    handle_tool_calls,
)
from ouroboros.openai_chat_custom import normalize_openai_custom_tool_calls
from ouroboros.request_wire_contract import (
    PendingWireAction,
    build_request_wire_profile,
    canonical_sha256,
)
from ouroboros.request_wire_refusal import read_wire_rejection
from ouroboros.request_wire_receipts import (
    WireAppliedAction,
    WireCandidateSpec,
    bind_wire_candidate,
    direct_openai_tool_candidate_ladder,
)
from ouroboros.request_wire_recovery import (
    register_wire_candidate,
    request_wire_call_scope,
)
from ouroboros.usage_accounting import (
    PhysicalAttemptCapture,
    PhysicalAttemptLimitExceeded,
)


def _target(model: str = "future-model-without-prefix"):
    return {
        "provider": "openai",
        "resolved_model": model,
        "usage_model": f"openai/{model}",
        "base_url": "https://api.openai.com/v1",
        "default_headers": {},
        "supports_openrouter_extensions": False,
        "supports_generation_cost": False,
    }


def _tools():
    return [
        {
            "type": "function",
            "function": {
                "name": "probe",
                "description": "Submit an exact marker.",
                "parameters": {
                    "type": "object",
                    "properties": {"marker": {"const": "ok"}},
                    "required": ["marker"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "second",
                "description": "Submit an integer.",
                "parameters": {
                    "type": "object",
                    "properties": {"value": {"type": "integer"}},
                    "required": ["value"],
                },
            },
        },
    ]


class _Response:
    def __init__(self, payload):
        self.payload = payload

    def model_dump(self):
        return copy.deepcopy(self.payload)


class _DialectError(Exception):
    def __init__(self, message: str, *, param: str, code: str | None = "unsupported_value"):
        super().__init__(message)
        self.status_code = 400
        self.code = code
        self.param = param
        self.body = {
            "error": {
                "code": code,
                "type": "invalid_request_error",
                "param": param,
                "message": message,
            }
        }


def _tool_response(*calls):
    return _Response({
        "id": "response-tools",
        "choices": [{
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": list(calls),
            }
        }],
        "usage": {"prompt_tokens": 120, "completion_tokens": 12},
    })


def _text_response(text="done"):
    return _Response({
        "id": "response-text",
        "choices": [{"message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": 80, "completion_tokens": 5},
    })


def _body_dialect_error():
    return _Response({
        "error": {
            "status_code": 400,
            "code": "unsupported_value",
            "param": "tools[0].type",
            "message": "custom tools are not supported",
        }
    })


def _body_parameter_error():
    return _Response({
        "error": {
            "status_code": 400,
            "code": "unsupported_parameter",
            "param": "temperature",
            "message": "Unsupported parameter: temperature",
        }
    })


def _custom_call(call_id, name, raw_input):
    return {
        "id": call_id,
        "type": "custom",
        "custom": {"name": name, "input": raw_input},
        "function": None,
    }


def _install_transport(monkeypatch, client, responses, *, no_proxy=False, max_sends=None):
    captured = []
    queue = list(responses)
    capture_holder = {"value": None}

    def create(**kwargs):
        captured.append(copy.deepcopy(kwargs))
        item = queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    endpoint = SimpleNamespace(create=create)
    remote = SimpleNamespace(chat=SimpleNamespace(completions=endpoint))
    monkeypatch.setattr(client, "_resolve_remote_target", lambda _model: _target())
    closer = SimpleNamespace(close=lambda: None)
    if no_proxy:
        monkeypatch.setattr(client, "_make_no_proxy_client", lambda *_a, **_k: (remote, closer))
    else:
        monkeypatch.setattr(client, "_get_remote_client", lambda _target: remote)

    sends = {"count": 0}

    def execute(request, send, before_dispatch=None):
        if max_sends is not None and sends["count"] >= max_sends:
            raise PhysicalAttemptLimitExceeded("test physical attempt rail exhausted")
        sends["count"] += 1
        response = send()
        attempt_id = f"attempt-{sends['count']}"
        capture_holder["value"] = PhysicalAttemptCapture(
            attempt_id=attempt_id,
            model=request.model,
            provider=request.provider,
            state="settled",
            candidate_measurement_kind="canonical_json_v1",
            candidate_raw_sha256=request.candidate_raw_sha256,
            candidate_manifest_ref={
                "path": f"physical/{attempt_id}.json",
                "call_id": attempt_id,
                "sha256": canonical_sha256(attempt_id),
            },
        )
        return response

    # The v7 split moved the remote send drivers into llm_fallback.py, which is
    # where `_execute_candidate` / `last_physical_attempt_capture` are read on
    # the chat path; patching the names llm.py merely re-exports would be dead.
    monkeypatch.setattr(llm_fallback, "_execute_candidate", execute)
    monkeypatch.setattr(
        llm_fallback,
        "last_physical_attempt_capture",
        lambda: capture_holder["value"],
    )
    return captured


def test_public_chat_model_agnostic_custom_normalize_and_continuation(monkeypatch):
    first = _tool_response(
        _custom_call("call-1", "probe", '{"marker":"ok"}'),
        _custom_call("call-2", "second", '{"value":2}'),
    )
    client = LLMClient(api_key="test")
    captured = _install_transport(monkeypatch, client, [first, _text_response()])
    initial = [{"role": "user", "content": "Use both tools."}]
    initial_snapshot = copy.deepcopy(initial)

    message, usage = client.chat(
        initial,
        "openai::future-model-without-prefix",
        tools=_tools(),
        reasoning_effort="medium",
        tool_choice="required",
    )

    assert initial == initial_snapshot
    assert [tool["type"] for tool in captured[0]["tools"]] == ["custom", "custom"]
    assert captured[0]["reasoning_effort"] == "medium"
    assert captured[0]["max_completion_tokens"] == 65536
    assert "max_tokens" not in captured[0]
    assert [call["type"] for call in message["tool_calls"]] == ["function", "function"]
    disclosure = usage["request_wire"]
    assert disclosure["requested_effort"] == disclosure["applied_effort"] == "medium"
    assert disclosure["requested_tool_dialect"] == "function"
    assert disclosure["applied_tool_dialect"] == "openai_chat_custom"
    assert disclosure["reason_code"] == "requested_wire_form"
    assert disclosure["ladder_ordinal"] == 1
    receipts = dispatch.pop_custom_validation_receipts(usage, message["tool_calls"])
    assert len(receipts) == 2 and all(item.allows_execution for item in receipts)

    history = [
        *initial,
        message,
        {"role": "tool", "tool_call_id": "call-1", "content": "first-result"},
        {"role": "tool", "tool_call_id": "call-2", "content": "second-result"},
    ]
    canonical_snapshot = copy.deepcopy(history)
    final, final_usage = client.chat(
        history,
        "openai::future-model-without-prefix",
        tools=_tools(),
        reasoning_effort="medium",
        tool_choice="none",
    )

    assert final["content"] == "done"
    assert history == canonical_snapshot
    physical_history = captured[1]["messages"]
    assert [call["type"] for call in physical_history[1]["tool_calls"]] == ["custom", "custom"]
    assert physical_history[2:] == history[2:]
    final_disclosure = final_usage["request_wire"]
    assert final_disclosure["requested_effort"] == "medium"
    assert final_disclosure["applied_effort"] == "medium"
    assert final_disclosure["applied_tool_dialect"] == "openai_chat_custom"
    assert final_disclosure["reason_code"] == "requested_wire_form"
    assert final_disclosure["applied_actions"] == []
    assert dispatch.CUSTOM_RECEIPTS_USAGE_KEY not in final_usage


def test_pending_custom_replacement_text_cannot_bind_compatibility():
    source = {
        "model": "future-model-without-prefix",
        "messages": [{"role": "user", "content": "Use a tool."}],
        "reasoning_effort": "medium",
        "tool_choice": "auto",
        "tools": _tools(),
    }
    replacement = PendingWireAction(
        build_request_wire_profile(
            _target(),
            source,
            api_surface="chat.completions",
        ),
        {
            "kind": "replace_dialect",
            "axis": "tool",
            "from": "function",
            "to": "openai_chat_custom",
            "reason_code": "provider_rejected_tool_dialect",
        },
    )
    candidate = bind_wire_candidate(
        target=_target(),
        api_surface="chat.completions",
        source_payload=source,
        candidate_spec=WireCandidateSpec(
            "openai_chat_custom",
            "medium",
            "provider_rejected_tool_dialect",
        ),
        requested_effort="medium",
        ladder_ordinal=2,
        applied_actions=(WireAppliedAction.pending(replacement),),
    )
    with request_wire_call_scope():
        register_wire_candidate(candidate, source_payload=source, target=_target())
        with pytest.raises(ValueError, match="requires a custom tool call"):
            dispatch.normalize_direct_openai_completion(
                {"role": "assistant", "content": "done"}, {}, None,
            )


def test_exact_rejections_preserve_custom_function_none_reason_order(monkeypatch):
    client = LLMClient(api_key="test")
    ladder = direct_openai_tool_candidate_ladder(
        "medium", remaining_physical_attempts=3,
    )
    assert [item.reason_code for item in ladder] == [
        "requested_wire_form",
        "provider_rejected_tool_dialect",
        "task_local_availability_fallback",
    ]
    captured = _install_transport(monkeypatch, client, [
        _DialectError("custom tools are not supported", param="tools[0].type"),
        _DialectError(
            "reasoning is not compatible with function tools; must use none",
            param="reasoning_effort",
        ),
        _text_response("degraded"),
    ])

    message, usage = client.chat(
        [{"role": "user", "content": "Use a tool."}],
        "openai::future-model-without-prefix",
        tools=_tools(),
        reasoning_effort="medium",
    )

    assert message["content"] == "degraded"
    assert [(item["tools"][0]["type"], item.get("reasoning_effort")) for item in captured] == [
        ("custom", "medium"),
        ("function", "medium"),
        ("function", "none"),
    ]
    disclosure = usage["request_wire"]
    assert disclosure["reason_code"] == "task_local_availability_fallback"
    assert disclosure["task_local"] is True
    assert disclosure["ladder_ordinal"] == 3
    assert disclosure["requested_effort"] == "medium"
    assert disclosure["applied_effort"] == "none"
    assert len(disclosure["applied_actions"]) == 1
    assert disclosure["applied_actions"][0]["source"] == "task_local"
    assert (
        disclosure["applied_actions"][0]["action"]["reason_code"]
        == "task_local_availability_fallback"
    )


@pytest.mark.parametrize(
    "rejection",
    [
        _DialectError("custom tools are not supported", param="tools[0].type"),
        _body_dialect_error(),
    ],
)
def test_exact_custom_rejection_uses_function_with_same_effort(
    monkeypatch,
    rejection,
):
    client = LLMClient(api_key="test")
    captured = _install_transport(monkeypatch, client, [rejection, _text_response()])

    _message, usage = client.chat(
        [{"role": "user", "content": "Use a tool."}],
        "openai::future-model-without-prefix",
        tools=_tools(),
        reasoning_effort="medium",
    )

    assert [(item["tools"][0]["type"], item["reasoning_effort"]) for item in captured] == [
        ("custom", "medium"),
        ("function", "medium"),
    ]
    disclosure = usage["request_wire"]
    assert disclosure["reason_code"] == "provider_rejected_tool_dialect"
    assert disclosure["ladder_ordinal"] == 2
    assert disclosure["applied_effort"] == "medium"


def test_body_parameter_recovery_stays_on_the_same_custom_rung(monkeypatch):
    client = LLMClient(api_key="test")
    captured = _install_transport(
        monkeypatch,
        client,
        [_body_parameter_error(), _text_response()],
    )

    _message, usage = client.chat(
        [{"role": "user", "content": "Use a tool."}],
        "openai::future-model-without-prefix",
        tools=_tools(),
        reasoning_effort="medium",
        temperature=0.2,
    )

    assert [item["tools"][0]["type"] for item in captured] == ["custom", "custom"]
    assert captured[0]["temperature"] == 0.2
    assert "temperature" not in captured[1]
    assert usage["request_wire"]["reason_code"] == "requested_wire_form"
    assert usage["request_wire"]["ladder_ordinal"] == 1


@pytest.mark.parametrize(("param", "message", "code"), [
    ("tools[0].custom.description", "Invalid 'tools[0].custom.description': string too long.", None),
    ("tools[0].function.parameters", "Invalid schema for function 'submit': 'marker' is not of type 'object'.", None),
    ("tools[0].custom.name", "Invalid 'tools[0].custom.name': string does not match pattern.", None),
    ("tool_choice", "Tool choice 'submit' not found in 'tools' parameter.", "invalid_value"),
    ("tools[0]", "This model's maximum context length is 128000 tokens. However, your messages resulted in 140000 tokens.",
     None),
])
def test_a_refused_part_of_a_tool_or_of_the_size_is_not_a_refused_form(monkeypatch, param, message, code):
    """The provider's category of every 400 beside a path: the form is not the reason, so no other form is sent."""
    client = LLMClient(api_key="test")
    captured = _install_transport(monkeypatch, client, [_DialectError(message, param=param, code=code)])
    with pytest.raises(_DialectError):
        client.chat([{"role": "user", "content": "Use a tool."}], "openai::future-model-without-prefix",
                    tools=_tools(), reasoning_effort="medium")
    assert [(item["tools"][0]["type"], item["reasoning_effort"]) for item in captured] == [("custom", "medium")]


@pytest.mark.parametrize(("own", "second", "forms"), [
    (("Invalid value: 'custom'. Expected 'function'.", "tools[0].type", None),
     ("function tools are not supported for ft:gpt-4.1:org:fast-reasoning", "tools"), ["custom", "function"]),
    (("Missing required parameter: 'tools[0].function'.", "tools[0].function", "missing_required_parameter"),
     ("'tools' is not supported with 'reasoning_effort' for this model", "tools"), ["custom", "function", "none"]),
])
def test_the_custom_form_is_refused_by_its_own_path_and_reasoning_goes_only_when_named(monkeypatch, own, second, forms):
    client = LLMClient(api_key="test")
    captured = _install_transport(monkeypatch, client, [
        _DialectError(own[0], param=own[1], code=own[2]), _DialectError(second[0], param=second[1]), _text_response()])
    with contextlib.nullcontext() if forms[-1] == "none" else pytest.raises(_DialectError):
        client.chat([{"role": "user", "content": "Use a tool."}], "openai::future-model-without-prefix",
                    tools=_tools(), reasoning_effort="medium")
    assert [item["tools"][0]["type"] if item["reasoning_effort"] == "medium" else "none" for item in captured] == forms


def test_caller_physical_rail_blocks_none_without_reordering(monkeypatch):
    client = LLMClient(api_key="test")
    captured = _install_transport(monkeypatch, client, [
        _DialectError("custom tools are not supported", param="tools[0].type"),
        _DialectError(
            "reasoning is not compatible with function tools; must use none",
            param="reasoning_effort",
        ),
    ], max_sends=2)

    with pytest.raises(PhysicalAttemptLimitExceeded):
        client.chat(
            [{"role": "user", "content": "Use a tool."}],
            "openai::future-model-without-prefix",
            tools=_tools(),
            reasoning_effort="medium",
        )
    assert [item["tools"][0]["type"] for item in captured] == ["custom", "function"]


def test_a_refused_reasoning_off_rung_ends_the_ladder(monkeypatch):
    """The task-local none rung is the last one: its own exact refusal is the provider's answer, never the same
    request sent again until a rail stops it."""
    client = LLMClient(api_key="test")
    refused = [_DialectError("custom tools are not supported", param="tools[0].type")] + [
        _DialectError("reasoning is not compatible with function tools; must use none", param="reasoning_effort")
        for _ in range(5)]
    captured = _install_transport(monkeypatch, client, refused)

    with pytest.raises(_DialectError, match="must use none"):
        client.chat(
            [{"role": "user", "content": "Use a tool."}],
            "openai::future-model-without-prefix",
            tools=_tools(),
            reasoning_effort="medium",
        )
    assert [(item["tools"][0]["type"], item["reasoning_effort"]) for item in captured] == [
        ("custom", "medium"),
        ("function", "medium"),
        ("function", "none"),
    ]


def test_no_proxy_uses_the_same_custom_physical_send(monkeypatch):
    client = LLMClient(api_key="test")
    captured = _install_transport(monkeypatch, client, [_text_response()], no_proxy=True)
    _message, usage = client.chat(
        [{"role": "user", "content": "Answer or call."}],
        "openai::future-model-without-prefix",
        tools=_tools(),
        reasoning_effort="medium",
        no_proxy=True,
    )
    assert captured[0]["tools"][0]["type"] == "custom"
    assert usage["request_wire"]["applied_tool_dialect"] == "openai_chat_custom"


@pytest.mark.parametrize("asynchronous", [False, True])
def test_public_async_api_preserves_tool_calls(tmp_path, monkeypatch, asynchronous):
    from ouroboros.usage_accounting import UsageScope, usage_scope

    client = LLMClient(api_key="test")
    captured = []

    def create(**kwargs):
        captured.append(kwargs)
        return _tool_response(_custom_call("call-one", "probe", '{"marker":"ok"}'))

    async def create_async(**kwargs):
        return create(**kwargs)

    remote = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=create_async if asynchronous else create)))
    monkeypatch.setattr(client, "_resolve_remote_target", lambda _model: _target())
    monkeypatch.setattr(client, "_get_async_remote_client" if asynchronous else "_get_remote_client",
                        lambda _target: remote)
    call = dict(messages=[{"role": "user", "content": "Use a tool."}], model="openai::future-model-without-prefix",
                tools=_tools(), reasoning_effort="medium")
    with usage_scope(UsageScope(drive_root=tmp_path, task_id="one-tool")):
        message, usage = asyncio.run(client.chat_async(**call)) if asynchronous else client.chat(**call)
    assert len(captured) == 1 and captured[0]["tools"][0]["type"] == "custom"
    assert message["tool_calls"][0]["function"] == {"name": "probe", "arguments": '{"marker":"ok"}'}
    assert len(usage["ledger_attempt_ids"]) == 1


@pytest.mark.parametrize(
    ("choice", "expected_choice", "expected_names"),
    [
        (
            {"type": "function", "function": {"name": "probe"}},
            {"type": "custom", "custom": {"name": "probe"}},
            ["probe", "second"],
        ),
        (
            {
                "type": "allowed_tools",
                "allowed_tools": {
                    "mode": "required",
                    "tools": [{"type": "function", "name": "probe"}],
                },
            },
            "required",
            ["probe"],
        ),
    ],
)
def test_public_chat_projects_named_and_allowed_choices(
    monkeypatch,
    choice,
    expected_choice,
    expected_names,
):
    client = LLMClient(api_key="test")
    captured = _install_transport(monkeypatch, client, [_tool_response(
        _custom_call("choice-call", "probe", '{"marker":"ok"}'),
    )])

    message, usage = client.chat(
        [{"role": "user", "content": "Choose exactly."}],
        "openai::future-model-without-prefix",
        tools=_tools(),
        reasoning_effort="medium",
        tool_choice=choice,
    )

    assert captured[0]["tool_choice"] == expected_choice
    assert [item["custom"]["name"] for item in captured[0]["tools"]] == expected_names
    assert usage["request_wire"]["applied_actions"] == []
    assert dispatch.pop_custom_validation_receipts(usage, message["tool_calls"])[0].allows_execution


def test_generic_effort_value_rejection_is_not_a_tool_dialect_rejection():
    source = {
        "model": "future-model-without-prefix",
        "messages": [{"role": "user", "content": "Use a tool."}],
        "reasoning_effort": "medium",
        "tool_choice": "auto",
        "tools": _tools(),
    }
    candidate = bind_wire_candidate(
        target=_target(),
        api_surface="chat.completions",
        source_payload=source,
        candidate_spec=WireCandidateSpec(
            "openai_chat_custom", "medium", "requested_wire_form",
        ),
        requested_effort="medium",
        ladder_ordinal=1,
    )
    error = _DialectError(
        "reasoning_effort value medium is unsupported for this model",
        param="reasoning_effort",
    )
    assert dispatch.exact_tool_dialect_rejection(read_wire_rejection(error), candidate) is False
    linked = _DialectError(
        "reasoning is not compatible with tools",
        param="reasoning_effort",
    )
    assert dispatch.exact_tool_dialect_rejection(read_wire_rejection(linked), candidate) is False
    exact = _DialectError(
        "reasoning is not compatible with custom tools",
        param="reasoning_effort",
    )
    assert dispatch.exact_tool_dialect_rejection(read_wire_rejection(exact), candidate) is True


def _invalid_custom_exchange(tool=None, raw_input='{"marker":"wrong"}'):
    selected_tool = copy.deepcopy(tool or _tools()[0])
    tool_name = selected_tool["function"]["name"]
    source = {
        "model": "future-model-without-prefix",
        "messages": [{"role": "user", "content": f"Use {tool_name}."}],
        "reasoning_effort": "medium",
        "tool_choice": "required",
        "tools": [selected_tool],
    }
    candidate = bind_wire_candidate(
        target=_target(),
        api_surface="chat.completions",
        source_payload=source,
        candidate_spec=WireCandidateSpec(
            "openai_chat_custom", "medium", "requested_wire_form"
        ),
        requested_effort="medium",
        ladder_ordinal=1,
    )
    calls, receipts = normalize_openai_custom_tool_calls([_custom_call(
        "call-invalid", tool_name, raw_input,
    )], candidate)
    return {"role": "assistant", "content": "", "tool_calls": calls}, receipts


def _receipt_usage(receipts):
    return {
        dispatch.REQUEST_WIRE_USAGE_KEY: {
            "candidate_sha256": receipts[0].candidate_sha256,
        },
        dispatch.CUSTOM_RECEIPTS_USAGE_KEY: receipts,
    }


class _FakeTools:
    CODE_TOOLS = set()

    def __init__(self):
        self.calls = []
        self._ctx = SimpleNamespace(task_metadata={})

    def get_timeout(self, _name):
        return 10

    def execute(self, name, args):
        self.calls.append((name, args))
        return "executed"

    def execute_result(self, name, args):
        # The loop reads the typed dispatch seam (D02); this fake adapts its
        # text exactly the way the real registry adapts a legacy handler.
        from ouroboros.tools.tool_result import LegacyTextResultAdapter

        return LegacyTextResultAdapter.from_text(name, self.execute(name, args))


def test_main_custom_schema_error_continues_without_handler(tmp_path):
    message, receipts = _invalid_custom_exchange()
    tools = _FakeTools()
    tools._ctx._request_wire_custom_receipts = receipts
    tools._ctx._current_llm_call_meta = {"round_id": "exec:round:9"}
    trace = {"tool_calls": []}
    messages = [dict(message)]
    logs = tmp_path / "logs"
    logs.mkdir()

    errors = handle_tool_calls(
        message["tool_calls"],
        tools,
        logs,
        "task",
        StatefulToolExecutor(),
        messages,
        trace,
        lambda _text: None,
    )

    assert errors == 1
    assert trace["tool_calls"][0]["round_id"] == "exec:round:9"
    assert tools.calls == []
    assert messages[-1]["role"] == "tool"
    assert "TOOL_ARG_ERROR" in messages[-1]["content"]


def test_main_schema_valid_custom_call_reaches_existing_handler(tmp_path):
    message, receipts = _invalid_custom_exchange(raw_input='{"marker":"ok"}')
    tools = _FakeTools()
    tools._ctx._request_wire_custom_receipts = receipts
    logs = tmp_path / "logs"
    logs.mkdir()

    errors = handle_tool_calls(
        message["tool_calls"],
        tools,
        logs,
        "task",
        StatefulToolExecutor(),
        [dict(message)],
        {"tool_calls": []},
        lambda _text: None,
    )

    assert errors == 0
    assert tools.calls == [("probe", {"marker": "ok"})]


def test_a_custom_call_the_schema_refuses_names_its_field_and_its_healthy_neighbour_runs(tmp_path):
    """The real knowledge_write schema on the custom route: a call without its required mode is refused by the exact
    schema before any handler, and the refusal names the field; the note and its history keep every byte. The valid
    read beside it in the same batch runs through the real registry."""
    import json

    from ouroboros import knowledge as store
    from ouroboros.tools.knowledge import get_tools as knowledge_tools
    from ouroboros.tools.registry import ToolContext, ToolRegistry

    schemas = {entry.name: entry.schema for entry in knowledge_tools()}
    candidate = bind_wire_candidate(
        target=_target(),
        api_surface="chat.completions",
        source_payload={
            "model": "future-model-without-prefix",
            "messages": [{"role": "user", "content": "Add the news to the note."}],
            "reasoning_effort": "medium",
            "tool_choice": "auto",
            "tools": [{"type": "function", "function": schemas[name]} for name in ("knowledge_write", "knowledge_read")],
        },
        candidate_spec=WireCandidateSpec("openai_chat_custom", "medium", "requested_wire_form"),
        requested_effort="medium",
        ladder_ordinal=1,
    )
    drive = tmp_path / "drive"
    target = store.resolve_knowledge_address(drive, "people/polina", "global")
    note = store.write_knowledge_note(target, "# Полина\n\n## Работа\n\nВыгрузки.\n").current
    journal = target.shelf.parent / "knowledge_history.jsonl"
    rows = journal.read_bytes()
    calls, receipts = normalize_openai_custom_tool_calls([
        _custom_call("call-write", "knowledge_write", json.dumps({
            "topic": "people/polina", "scope": "global", "content": "\n## Новость\n\nЗапрос.\n",
            "expected_revision": note.revision})),
        _custom_call("call-read", "knowledge_read", json.dumps({"topic": "people/polina", "scope": "global"})),
    ], candidate)
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=drive)
    registry.set_context(ToolContext(repo_dir=tmp_path, drive_root=drive, task_id="custom"))
    registry._ctx._request_wire_custom_receipts = receipts
    logs = tmp_path / "logs"
    logs.mkdir()
    messages = [{"role": "assistant", "content": "", "tool_calls": calls}]

    errors = handle_tool_calls(calls, registry, logs, "task", StatefulToolExecutor(), messages, {"tool_calls": []},
                               lambda _text: None)

    replies = {item["tool_call_id"]: item["content"] for item in messages if item.get("role") == "tool"}
    assert errors == 1, replies
    assert ("Arguments for 'knowledge_write' failed the exact custom-tool schema (schema_validation_failed): "
            "'mode' is a required property. Correct the arguments") in replies["call-write"], replies
    assert note.revision in replies["call-read"] and "Выгрузки." in replies["call-read"], replies
    assert target.path.read_bytes() == note.raw and journal.read_bytes() == rows


def test_a_custom_call_whose_name_is_no_bare_token_is_named_by_its_length_and_given_the_call_form(tmp_path):
    """The arguments pasted into a custom call's name: the exact schema refuses it as an unknown tool before any
    handler, the refusal repeats nothing from that name and gives the call's form in place of asking to correct the
    arguments; a bare unknown name keeps its exact refusal."""
    from ouroboros.tool_policy import call_form_line, miss_label
    from ouroboros.tools.knowledge import get_tools as knowledge_tools
    from ouroboros.tools.registry import ToolContext, ToolRegistry

    schemas = {entry.name: entry.schema for entry in knowledge_tools()}
    candidate = bind_wire_candidate(
        target=_target(),
        api_surface="chat.completions",
        source_payload={
            "model": "future-model-without-prefix",
            "messages": [{"role": "user", "content": "Read the note."}],
            "reasoning_effort": "medium",
            "tool_choice": "auto",
            "tools": [{"type": "function", "function": schemas["knowledge_read"]}],
        },
        candidate_spec=WireCandidateSpec("openai_chat_custom", "medium", "requested_wire_form"),
        requested_effort="medium",
        ladder_ordinal=1,
    )
    glued = 'knowledge_read {"topic": "CANARY-7f3a9e"}'
    calls, receipts = normalize_openai_custom_tool_calls([
        _custom_call("call-glued", glued, "{}"), _custom_call("call-bare", "knowledge_lookup", "{}")], candidate)
    assert [receipt.error_code for receipt in receipts] == ["unknown_tool", "unknown_tool"]
    drive = tmp_path / "drive"
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=drive)
    registry.set_context(ToolContext(repo_dir=tmp_path, drive_root=drive, task_id="custom"))
    registry._ctx._request_wire_custom_receipts = receipts
    logs = tmp_path / "logs"
    logs.mkdir()
    messages = [{"role": "assistant", "content": "", "tool_calls": calls}]

    errors = handle_tool_calls(calls, registry, logs, "task", StatefulToolExecutor(), messages, {"tool_calls": []},
                               lambda _text: None)

    replies = {item["tool_call_id"]: item["content"] for item in messages if item.get("role") == "tool"}
    assert errors == 2, replies
    assert (f"⚠️ TOOL_ARG_ERROR: Arguments for {miss_label(glued)} failed the exact custom-tool schema "
            f"(unknown_tool). {call_form_line(False)}") in replies["call-glued"], replies
    assert "canary" not in replies["call-glued"].lower() and "Correct the arguments" not in replies["call-glued"]
    assert ("⚠️ TOOL_ARG_ERROR: Arguments for 'knowledge_lookup' failed the exact custom-tool schema "
            "(unknown_tool). Correct the arguments and call the tool again.") in replies["call-bare"], replies


def test_custom_declined_spellings_offer_canonical_syntax_without_dispatch(tmp_path):
    import json

    from ouroboros.tools.registry import ToolContext, ToolRegistry

    work = tmp_path / "work"
    work.mkdir()
    for name in ("unchanged.txt", "changed.txt"):
        (work / name).write_text("before\n", encoding="utf-8")
    drive = tmp_path / "drive"
    registry = ToolRegistry(repo_dir=work, drive_root=drive)
    registry.set_context(ToolContext(repo_dir=work, drive_root=drive, task_id="custom-args"))
    schemas = [registry.get_schema_by_name(name) for name in ("edit_batch", "schedule_subagent")]
    candidate = bind_wire_candidate(
        target=_target(), api_surface="chat.completions",
        source_payload={"model": "future-model-without-prefix", "messages": [{"role": "user", "content": "Use the fixture."}],
                        "reasoning_effort": "medium", "tool_choice": "auto", "tools": schemas},
        candidate_spec=WireCandidateSpec("openai_chat_custom", "medium", "requested_wire_form"),
        requested_effort="medium", ladder_ordinal=1,
    )
    edit = {"old_str": "before", "new_str": "after"}
    actor = {"subagent_id": "fixture", "objective": "Read the fixture", "expected_output": "One sentence"}
    specs = [
        ("shared", "edit_batch", {"path": "unchanged.txt", "edits": [edit]}),
        ("other_edit_error", "edit_batch", {"path": "unchanged.txt",
            "edits": [{**edit, "path": "unchanged.txt", "count": "wrong-type"}]}),
        ("title", "schedule_subagent", {**actor, "title": "Fixture notes"}),
        ("unknown", "schedule_subagent", {**actor, "fixture_extra": "not a field"}),
        ("canonical", "edit_batch", {"edits": [{**edit, "path": "changed.txt"}]}),
    ]
    raw = {call_id: json.dumps(args) for call_id, _name, args in specs}
    calls, receipts = normalize_openai_custom_tool_calls([
        _custom_call(call_id, name, raw[call_id]) for call_id, name, _ in specs
    ], candidate)
    assert [receipt.allows_execution for receipt in receipts] == [False, False, False, False, True]
    assert {r.tool_call_id: r.arguments_sha256 for r in receipts} == {
        call_id: canonical_sha256(text) for call_id, text in raw.items()}
    registry._ctx._request_wire_custom_receipts = receipts
    logs = tmp_path / "logs"
    logs.mkdir()
    messages = [{"role": "assistant", "content": "", "tool_calls": calls}]
    assert handle_tool_calls(calls, registry, logs, "task", StatefulToolExecutor(), messages, {"tool_calls": []},
                             lambda _text: None) == 4

    replies = {row["tool_call_id"]: row["content"] for row in messages if row.get("role") == "tool"}
    assert "put `path` inside each edit" in replies["shared"]
    assert '{"edits":[{"path":"example.txt","old_str":"before","new_str":"after"}]}' in replies["shared"]
    assert "remove `title`" in replies["title"] and "`objective` names the work" in replies["title"]
    assert "`expected_output`" in replies["title"]
    assert "edits/0/count" in replies["other_edit_error"] and "Canonical syntax" not in replies["other_edit_error"]
    assert "schema_validation_failed" in replies["unknown"] and "Canonical syntax" not in replies["unknown"]
    assert (work / "unchanged.txt").read_text(encoding="utf-8") == "before\n"
    assert (work / "changed.txt").read_text(encoding="utf-8") == "after\n"
    assert not registry._ctx.pending_events


def test_custom_receipt_rejects_canonical_argument_tampering():
    message, receipts = _invalid_custom_exchange()
    message["tool_calls"][0]["function"]["arguments"] = '{"marker":"ok"}'
    usage = _receipt_usage(receipts)
    with pytest.raises(ValueError, match="differs from canonical calls"):
        dispatch.pop_custom_validation_receipts(usage, message["tool_calls"])

    usage = _receipt_usage(receipts)
    usage[dispatch.REQUEST_WIRE_USAGE_KEY]["candidate_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="differs from physical candidate"):
        dispatch.pop_custom_validation_receipts(usage, _invalid_custom_exchange()[0]["tool_calls"])


def test_bounded_custom_error_continuation_answers_every_returned_call():
    source = {
        "model": "future-model-without-prefix",
        "messages": [{"role": "user", "content": "Use both."}],
        "reasoning_effort": "medium",
        "tool_choice": "required",
        "tools": _tools(),
    }
    candidate = bind_wire_candidate(
        target=_target(),
        api_surface="chat.completions",
        source_payload=source,
        candidate_spec=WireCandidateSpec(
            "openai_chat_custom", "medium", "requested_wire_form"
        ),
        requested_effort="medium",
        ladder_ordinal=1,
    )
    calls, receipts = normalize_openai_custom_tool_calls([
        _custom_call("call-invalid", "probe", '{"marker":"wrong"}'),
        _custom_call("call-valid", "second", '{"value":2}'),
    ], candidate)

    continuation = dispatch.custom_tool_error_continuation(
        {"role": "assistant", "content": "", "tool_calls": calls},
        receipts,
    )

    assert [item["tool_call_id"] for item in continuation[1:]] == [
        "call-invalid",
        "call-valid",
    ]
    assert all("TOOL_ARG_ERROR" in item["content"] for item in continuation[1:])


def test_function_origin_remains_schema_tolerant(tmp_path):
    tools = _FakeTools()
    logs = tmp_path / "logs"
    logs.mkdir()
    result = _execute_single_tool(
        tools,
        {
            "id": "function-origin",
            "type": "function",
            "function": {"name": "probe", "arguments": '{"marker":"wrong"}'},
        },
        logs,
        "task",
    )
    assert result["is_error"] is False
    assert tools.calls == [("probe", {"marker": "wrong"})]


def test_context_fit_counts_larger_direct_custom_projection():
    messages = [{"role": "user", "content": "x"}]
    canonical = estimate_context_prompt_tokens(messages, _tools())
    projected = estimate_context_prompt_tokens(
        messages,
        _tools(),
        provider="openai",
        reasoning_effort="medium",
    )
    assert projected > canonical
    assert estimate_context_prompt_tokens(
        messages,
        _tools(),
        provider="openrouter",
        reasoning_effort="medium",
    ) == canonical
