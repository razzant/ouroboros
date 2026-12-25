"""Pure direct-OpenAI Chat custom-tool codec contracts."""

from __future__ import annotations

import copy
import json
import pathlib
import re

import pytest
from jsonschema import Draft7Validator, Draft202012Validator

from ouroboros.openai_chat_custom import (
    JSON_OBJECT_LARK_GRAMMAR,
    MAX_CUSTOM_DESCRIPTION_CHARS,
    CustomToolProjectionError,
    ProjectedCustomToolCatalog,
    custom_receipts_prove_wire_acceptance,
    normalize_openai_custom_tool_calls,
    project_function_tool_request_to_openai_custom,
    project_function_tools_to_openai_custom,
    project_messages_for_openai_custom,
    project_tool_choice_for_openai_custom,
    reencode_canonical_calls_for_openai_custom,
)
from ouroboros.request_wire_contract import canonical_json
from ouroboros.request_wire_receipts import WireCandidateSpec, bind_wire_candidate
from tests.test_mcp_headers_loopback import loopback  # noqa: F401
from tests.test_mcp_redirects import recorder  # noqa: F401

_SCHEMA_CLAUSE = "Input must be one JSON object matching this schema: "


def _tools():
    return [
        {
            "type": "function",
            "function": {
                "name": "probe",
                "description": "Submit the marker.",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "marker": {
                            "type": "string",
                            "enum": ["ok"],
                            "description": "Nested prose is not needed on wire.",
                        },
                    },
                    "required": ["marker"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "second",
                "description": "Return a number.",
                "parameters": {
                    "type": "object",
                    "properties": {"value": {"type": "integer"}},
                    "required": ["value"],
                },
            },
        },
    ]


def _wire_candidate(tools=None, *, dialect="openai_chat_custom"):
    source = {
        "model": "gpt-future",
        "messages": [{"role": "user", "content": "Use one tool."}],
        "reasoning_effort": "high",
        "tool_choice": "required",
        "tools": copy.deepcopy(tools if tools is not None else _tools()),
    }
    return bind_wire_candidate(
        target={
            "provider": "openai",
            "resolved_model": "gpt-future",
            "usage_model": "openai/gpt-future",
            "base_url": "https://api.openai.example/v1",
        },
        api_surface="chat.completions",
        source_payload=source,
        candidate_spec=WireCandidateSpec(dialect, "high", "requested_wire_form"),
        requested_effort="high",
        ladder_ordinal=1,
    )


def _projected_schema(catalog, name):
    tool = next(item for item in catalog.wire_tools() if item["custom"]["name"] == name)
    _, separator, schema_json = tool["custom"]["description"].rpartition(_SCHEMA_CLAUSE)
    assert separator == _SCHEMA_CLAUSE
    value = json.loads(schema_json)
    assert isinstance(value, dict)
    return value


def _schema_text(schema):
    """A schema as a tool that fits whole carries it: canonical, with non-ASCII text as written."""
    return json.dumps(schema, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _lead_one_over_the_whole_schema(schema):
    """A lead one character too long to stand beside the whole schema: the structure alone is sent."""
    return "l" * max(1, MAX_CUSTOM_DESCRIPTION_CHARS - len(_SCHEMA_CLAUSE + _schema_text(schema)))


def _assert_validator_parity(schema, cases, validator_class, *, lead=None):
    tool = copy.deepcopy(_tools()[0])
    tool["function"]["parameters"] = schema
    tool["function"]["description"] = lead or _lead_one_over_the_whole_schema(schema)
    compact = _projected_schema(project_function_tools_to_openai_custom([tool]), "probe")
    validator_class.check_schema(schema)
    validator_class.check_schema(compact)
    original_validator = validator_class(schema)
    compact_validator = validator_class(compact)
    for instance, expected_valid in cases:
        assert original_validator.is_valid(instance) is expected_valid
        assert compact_validator.is_valid(instance) is expected_valid
    return compact


def test_projection_is_deterministic_structural_and_schema_bound():
    tools = _tools()
    first = project_function_tools_to_openai_custom(tools)
    second = project_function_tools_to_openai_custom(list(reversed(tools)))
    assert first == second
    assert first.tool_names == ("probe", "second")
    assert first.serialized_bytes == len(first.wire_tools_json.encode("utf-8"))
    assert all(
        len(tool["custom"]["description"]) <= MAX_CUSTOM_DESCRIPTION_CHARS
        for tool in first.wire_tools()
    )
    probe_description = first.wire_tools()[0]["custom"]["description"]
    assert '"enum":["ok"]' in probe_description
    assert first.schema_binding("probe").schema()["properties"]["marker"]["description"]


def test_a_tool_that_fits_whole_keeps_its_wire_and_a_larger_one_keeps_structure_lead_and_whole_fields():
    """OpenAI bounds custom.description in code points, and the schema inside it is all the model reads of a
    tool's fields. Up to the bound a tool's lead and whole schema go as the function dialect sends them, every
    annotation included and non-ASCII prose as written, one character each; one character over, the same tool
    keeps its lead whole and restores whole eligible fields in the remaining room. The bound schema is the
    original either way."""
    tool = copy.deepcopy(_tools()[0])
    function = tool["function"]
    lead = function["description"]
    field = function["parameters"]["properties"]["marker"]
    field.update({"default": "ok", "x-note": "kept", "description": ""})
    structure = copy.deepcopy(function["parameters"])
    for annotation in ("default", "x-note", "description", "type"):  # an all-string enum already says string
        del structure["properties"]["marker"][annotation]
    room = MAX_CUSTOM_DESCRIPTION_CHARS - len(lead + "\n" + _SCHEMA_CLAUSE + _schema_text(function["parameters"]))

    def projected(prose, description=lead):
        field["description"], function["description"] = prose, description
        catalog = project_function_tools_to_openai_custom([tool])
        assert catalog.schema_binding("probe").schema() == function["parameters"]
        return catalog.wire_tools()[0]["custom"]["description"]

    at_the_bound = projected("я" * room)
    assert len(at_the_bound) == MAX_CUSTOM_DESCRIPTION_CHARS
    assert at_the_bound == lead + "\n" + _SCHEMA_CLAUSE + _schema_text(function["parameters"])
    assert "я" * room in at_the_bound and '"default":"ok"' in at_the_bound and '"x-note":"kept"' in at_the_bound
    assert _projected_schema(project_function_tools_to_openai_custom([tool]), "probe") == function["parameters"]
    structure["properties"]["marker"]["default"] = "ok"
    just_over = copy.deepcopy(structure)
    just_over["properties"]["marker"]["description"] = "я" * (room + 1)
    assert projected("я" * (room + 1)) == lead + "\n" + _SCHEMA_CLAUSE + _schema_text(just_over)
    assert projected("я" * (room + 100)) == lead + "\n" + _SCHEMA_CLAUSE + canonical_json(structure)
    # A tool without a lead is its schema alone, under the same bound.
    assert projected("p", description=None) == _SCHEMA_CLAUSE + _schema_text(function["parameters"])


def test_compaction_drops_only_the_string_type_an_all_string_enum_already_states():
    """The structure-only form is what an over-bound tool spends its room on (schedule_subagent sat 2
    characters under the bound): a non-empty all-string enum validates exactly the same without its
    ``"type":"string"``, so the compact form leaves that out; any other enum keeps its type, and the
    schema bound for argument validation keeps everything."""
    from ouroboros.openai_chat_custom import _compact_schema

    strings = {"type": "string", "enum": ["a", "b"], "description": "d"}
    assert _compact_schema(strings) == {"enum": ["a", "b"]}
    for kept in ({"type": "string", "enum": []}, {"type": "string", "enum": ["a", 1]},
                 {"type": "integer", "enum": [1, 2]}, {"type": ["string", "null"], "enum": ["a", None]}):
        assert _compact_schema(kept)["type"] == kept["type"], kept
    for value, valid in (("a", True), ("c", False), (1, False), (None, False)):
        assert Draft202012Validator(_compact_schema(strings)).is_valid(value) is valid
        assert Draft202012Validator(strings).is_valid(value) is valid
    tool = {"type": "function", "function": {"name": "probe", "description": "x" * 4000, "parameters": {
        "type": "object", "properties": {"mode": strings}, "required": ["mode"]}}}
    catalog = project_function_tools_to_openai_custom([tool])
    assert '"mode":{"enum":["a","b"]}' in catalog.wire_tools()[0]["custom"]["description"]
    assert catalog.schema_binding("probe").schema() == tool["function"]["parameters"]


def test_compaction_preserves_literal_enum_and_const_objects_exactly():
    literal_enum = {"title": "literal", "description": "literal", "x-tag": "literal"}
    literal_const = {
        "properties": {"title": "literal"},
        "description": "literal",
        "x-tag": "literal",
    }
    schema = {
        "type": "object",
        "properties": {
            "enum_value": {"enum": [literal_enum]},
            "const_value": {"const": literal_const},
        },
        "required": ["enum_value", "const_value"],
        "additionalProperties": False,
        "description": "schema prose is removable",
    }
    compact = _assert_validator_parity(schema, [
        ({"enum_value": literal_enum, "const_value": literal_const}, True),
        ({"enum_value": {"title": "literal"}, "const_value": literal_const}, False),
        ({"enum_value": literal_enum, "const_value": {"description": "literal"}}, False),
    ], Draft202012Validator)

    assert compact["properties"]["enum_value"]["enum"] == [literal_enum]
    assert compact["properties"]["const_value"]["const"] == literal_const
    assert "description" not in compact


def test_compaction_preserves_draft7_dependency_behavior_and_nested_schemas():
    schema = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "type": "object",
        "definitions": {
            "description": {
                "type": "string",
                "minLength": 2,
                "description": "nested schema prose",
            },
        },
        "properties": {
            "description": {"type": "string"},
            "title": {"$ref": "#/definitions/description"},
            "mode": {"type": "string"},
            "detail": {"type": "object"},
        },
        "patternProperties": {"^x-": {"type": "integer"}},
        "dependencies": {
            "description": ["title"],
            "mode": {
                "properties": {
                    "detail": {"const": {"description": "literal dependency value"}},
                },
                "required": ["detail"],
                "description": "dependency schema prose",
            },
        },
        "description": "root schema prose",
    }
    # Keep this case a structure-only witness, independently of greedy packing.
    structure = copy.deepcopy(schema)
    del structure["description"]
    del structure["definitions"]["description"]["description"]
    del structure["dependencies"]["mode"]["description"]
    lead = "l" * (MAX_CUSTOM_DESCRIPTION_CHARS - len(_SCHEMA_CLAUSE + _schema_text(structure)) - 1)
    compact = _assert_validator_parity(schema, [
        ({}, True),
        ({"description": "present"}, False),
        ({"description": "present", "title": "ok"}, True),
        ({"description": "present", "title": "x"}, False),
        ({"mode": "on"}, False),
        ({"mode": "on", "detail": {"description": "literal dependency value"}}, True),
        ({"mode": "on", "detail": {}}, False),
        ({"x-count": 3}, True),
        ({"x-count": "3"}, False),
    ], Draft7Validator, lead=lead)

    assert compact["dependencies"]["description"] == ["title"]
    assert "description" not in compact["definitions"]["description"]
    assert "description" not in compact["dependencies"]["mode"]


def test_custom_json_number_grammar_matches_json_number_syntax():
    match = re.search(r"^NUMBER: /(.+)/$", JSON_OBJECT_LARK_GRAMMAR, re.MULTILINE)
    assert match is not None
    number_pattern = re.compile(match.group(1))
    for value in ("0", "-0", "17", "-17", "1.25", "-0.5", "1e9", "1E-9", "1.2e+3"):
        assert number_pattern.fullmatch(value), value
    for value in ("+1", "01", "-01", ".5", "1.", "1e", "1e+", "NaN", "Infinity"):
        assert not number_pattern.fullmatch(value), value
    assert "SIGNED_NUMBER" not in JSON_OBJECT_LARK_GRAMMAR


def test_custom_json_string_grammar_matches_json_escape_syntax():
    match = re.search(r"^ESCAPED_STRING: /(.+)/$", JSON_OBJECT_LARK_GRAMMAR, re.MULTILINE)
    assert match is not None
    string_pattern = re.compile(match.group(1))
    for value in (
        r'""',
        r'"plain"',
        r'"quote:\""',
        r'"solidus:\/"',
        r'"backslash:\\"',
        r'"\b\f\n\r\t"',
        r'"\u0041"',
    ):
        assert string_pattern.fullmatch(value), value
    for value in (
        r'"\q"',
        r'"\x41"',
        r'"\u123"',
        r'"\uZZZZ"',
        '"line\nbreak"',
        '"tab\tcharacter"',
    ):
        assert not string_pattern.fullmatch(value), value


def test_projection_rejects_mixed_duplicate_and_unrepresentable_catalogs():
    with pytest.raises(CustomToolProjectionError, match="at least one"):
        project_function_tools_to_openai_custom([])
    with pytest.raises(CustomToolProjectionError, match="function tools only"):
        project_function_tools_to_openai_custom([{"type": "web_search"}])
    with pytest.raises(CustomToolProjectionError, match="duplicate"):
        project_function_tools_to_openai_custom([_tools()[0], _tools()[0]])
    huge = _tools()[0]
    huge = copy.deepcopy(huge)
    huge["function"]["parameters"]["properties"]["marker"]["enum"] = [
        f"value-{index:04d}" for index in range(1000)
    ]
    with pytest.raises(CustomToolProjectionError, match="exceeds"):
        project_function_tools_to_openai_custom([huge])


@pytest.mark.parametrize("available", [1, 2, 3])
def test_description_limit_holds_at_truncation_marker_boundary(available):
    base_schema = {"type": "object", "properties": {"x": {"const": ""}}}
    base_clause_length = len(_SCHEMA_CLAUSE + canonical_json(base_schema))
    filler_length = (
        MAX_CUSTOM_DESCRIPTION_CHARS - 1 - available - base_clause_length
    )
    schema = {
        "type": "object",
        "properties": {"x": {"const": "x" * filler_length}},
    }
    tool = copy.deepcopy(_tools()[0])
    tool["function"]["description"] = "verbose prose"
    tool["function"]["parameters"] = schema

    description = project_function_tools_to_openai_custom([tool]).wire_tools()[0][
        "custom"
    ]["description"]
    schema_clause = _SCHEMA_CLAUSE + canonical_json(schema)

    assert len(description) <= MAX_CUSTOM_DESCRIPTION_CHARS
    assert description.endswith(schema_clause)
    if available < 3:
        assert description == schema_clause
    else:
        assert description == "...\n" + schema_clause


def test_tool_choice_and_assistant_call_round_trip_leave_canonical_history_unchanged():
    catalog = project_function_tools_to_openai_custom(_tools())
    assert project_tool_choice_for_openai_custom("required", catalog) == "required"
    assert project_tool_choice_for_openai_custom(
        {"type": "function", "function": {"name": "probe"}}, catalog
    ) == {"type": "custom", "custom": {"name": "probe"}}
    assert project_tool_choice_for_openai_custom(
        {"type": "tool", "name": "second"}, catalog
    ) == {"type": "custom", "custom": {"name": "second"}}

    messages = [
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": {"name": "probe", "arguments": '{"marker":"ok"}'},
        }]},
        {"role": "tool", "tool_call_id": "call_1", "content": '{"done":true}'},
    ]
    original = copy.deepcopy(messages)
    projected = project_messages_for_openai_custom(messages, catalog)
    assert messages == original
    assert projected[0]["tool_calls"] == [{
        "id": "call_1",
        "type": "custom",
        "custom": {"name": "probe", "input": '{"marker":"ok"}'},
    }]
    assert projected[1] == messages[1]


def test_request_projection_narrows_allowed_custom_tools_and_preserves_other_choices():
    required = project_function_tool_request_to_openai_custom(_tools(), {
        "type": "allowed_tools",
        "allowed_tools": {
            "mode": "required",
            "tools": [{"type": "function", "name": "probe"}],
        },
    })
    assert required.catalog.tool_names == ("probe",)
    assert required.catalog.schema_binding("probe") is not None
    assert required.catalog.schema_binding("second") is None
    assert [tool["custom"]["name"] for tool in required.catalog.wire_tools()] == ["probe"]
    assert required.tool_choice == "required"

    auto = project_function_tool_request_to_openai_custom(_tools(), {
        "type": "allowed_tools",
        "allowed_tools": {"mode": "auto", "tools": ["second"]},
    })
    assert auto.catalog.tool_names == ("second",)
    assert auto.tool_choice == "auto"

    named = project_function_tool_request_to_openai_custom(
        _tools(),
        {"type": "function", "function": {"name": "probe"}},
    )
    assert named.catalog.tool_names == ("probe", "second")
    assert named.tool_choice == {"type": "custom", "custom": {"name": "probe"}}


@pytest.mark.parametrize("allowed_tools, message", [
    ({"mode": "auto", "tools": []}, "requires tool names"),
    ({"mode": "auto", "tools": ["missing"]}, "unknown tool"),
    ({"mode": "sometimes", "tools": ["probe"]}, "mode must be auto or required"),
])
def test_request_projection_rejects_invalid_allowed_custom_subsets(allowed_tools, message):
    with pytest.raises(CustomToolProjectionError, match=message):
        project_function_tool_request_to_openai_custom(_tools(), {
            "type": "allowed_tools",
            "allowed_tools": allowed_tools,
        })


@pytest.mark.parametrize("call", [None, []])
def test_canonical_replay_rejects_non_mapping_calls(call):
    catalog = project_function_tools_to_openai_custom(_tools())
    with pytest.raises(CustomToolProjectionError, match="must be a mapping"):
        reencode_canonical_calls_for_openai_custom([call], catalog)


@pytest.mark.parametrize("call_id", [None, "", 0])
def test_canonical_replay_rejects_missing_or_empty_call_ids(call_id):
    catalog = project_function_tools_to_openai_custom(_tools())
    with pytest.raises(CustomToolProjectionError, match="missing or empty"):
        reencode_canonical_calls_for_openai_custom([{
            "id": call_id,
            "type": "function",
            "function": {"name": "probe", "arguments": '{"marker":"ok"}'},
        }], catalog)


def test_canonical_replay_rejects_duplicate_call_ids_as_one_invalid_batch():
    catalog = project_function_tools_to_openai_custom(_tools())
    call = {
        "id": "call_duplicate",
        "type": "function",
        "function": {"name": "probe", "arguments": '{"marker":"ok"}'},
    }
    with pytest.raises(CustomToolProjectionError, match="duplicate"):
        reencode_canonical_calls_for_openai_custom([call, copy.deepcopy(call)], catalog)


@pytest.mark.parametrize(("call", "message"), [
    ({
        "id": " call_padded ",
        "type": "function",
        "function": {"name": "probe", "arguments": "{}"},
    }, "id has surrounding whitespace"),
    ({
        "id": "call_numeric_name",
        "type": "function",
        "function": {"name": 123, "arguments": "{}"},
    }, "name is missing or empty"),
    ({
        "id": "call_wrong_type",
        "type": "custom",
        "function": {"name": "probe", "arguments": "{}"},
    }, "type must be exactly function"),
])
def test_canonical_replay_rejects_coerced_or_noncanonical_identity(call, message):
    catalog = project_function_tools_to_openai_custom(_tools())
    with pytest.raises(CustomToolProjectionError, match=message):
        reencode_canonical_calls_for_openai_custom([call], catalog)


def test_custom_calls_normalize_and_full_schema_receipt_gates_execution():
    candidate = _wire_candidate()
    valid_calls, valid_receipts = normalize_openai_custom_tool_calls([{
        "id": "call_ok",
        "type": "custom",
        "custom": {"name": "probe", "input": '{"marker":"ok"}'},
        "function": None,
    }], candidate)
    assert valid_calls == [{
        "id": "call_ok",
        "type": "function",
        "function": {"name": "probe", "arguments": '{"marker":"ok"}'},
    }]
    assert valid_receipts[0].allows_execution
    assert custom_receipts_prove_wire_acceptance(valid_receipts)

    invalid_calls, invalid_receipts = normalize_openai_custom_tool_calls([{
        "id": "call_bad",
        "type": "custom",
        "custom": {"name": "probe", "input": '{"marker":"wrong"}'},
    }], candidate)
    assert invalid_calls == [{
        "id": "call_bad",
        "type": "function",
        "function": {"name": "probe", "arguments": '{"marker":"wrong"}'},
    }]
    assert invalid_receipts[0].error_code == "schema_validation_failed"
    assert not invalid_receipts[0].allows_execution
    assert custom_receipts_prove_wire_acceptance(invalid_receipts)
    # The refusal says which constraint failed where, in jsonschema's own words, bounded; a valid call carries none.
    assert invalid_receipts[0].detail == "marker: 'wrong' is not one of ['ok']" and valid_receipts[0].detail == ""
    _, long_receipts = normalize_openai_custom_tool_calls([{
        "id": "call_long",
        "type": "custom",
        "custom": {"name": "probe", "input": json.dumps({"marker": "w" * 5000})},
    }], candidate)
    detail = long_receipts[0].detail
    assert detail.startswith("marker: 'www") and "OMISSION NOTE" in detail and len(detail) == 200

    _, malformed = normalize_openai_custom_tool_calls([{
        "id": "call_malformed",
        "type": "custom",
        "custom": {"name": "probe", "input": "not-json"},
    }], candidate)
    assert not custom_receipts_prove_wire_acceptance(malformed)


def test_invalid_bound_schema_is_catalog_defect_but_still_proves_custom_wire():
    tools = copy.deepcopy(_tools())
    tools[0]["function"]["parameters"]["properties"]["marker"]["type"] = (
        "not-a-json-schema-type"
    )
    candidate = _wire_candidate(tools)
    canonical_calls, receipts = normalize_openai_custom_tool_calls([{
        "id": "call_invalid_schema",
        "type": "custom",
        "custom": {"name": "probe", "input": '{"marker":"ok"}'},
    }], candidate)

    assert canonical_calls[0]["function"]["arguments"] == '{"marker":"ok"}'
    assert receipts[0].decoded_object is True
    assert receipts[0].error_code == "invalid_schema"
    assert not receipts[0].allows_execution
    assert custom_receipts_prove_wire_acceptance(receipts)


def test_missing_local_schema_ref_returns_typed_non_executable_receipt():
    tools = copy.deepcopy(_tools())
    tools[0]["function"]["parameters"] = {
        "type": "object",
        "properties": {"marker": {"$ref": "#/$defs/missing"}},
    }
    candidate = _wire_candidate(tools)

    _, receipts = normalize_openai_custom_tool_calls([{
        "id": "call_missing_ref",
        "type": "custom",
        "custom": {"name": "probe", "input": '{"marker":"ok"}'},
    }], candidate)

    assert receipts[0].decoded_object is True
    assert receipts[0].error_code == "invalid_schema"
    assert not receipts[0].allows_execution
    assert custom_receipts_prove_wire_acceptance(receipts)


def _mcp_input_schema_app(schema):
    from mcp import types
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("custom-schema-refs", host="127.0.0.1", log_level="WARNING")

    @server._mcp_server.list_tools()
    async def list_tools():
        return [types.Tool(name="probe", inputSchema=schema)]

    return server.streamable_http_app()


@pytest.mark.parametrize(("keyword", "dialect", "relative"), [
    ("$ref", None, False),
    ("$dynamicRef", None, False),
    ("$ref", "http://json-schema.org/draft-07/schema#", False),
    ("$ref", None, True),
])
def test_mcp_custom_arguments_never_fetch_external_schema_refs(loopback, recorder, monkeypatch, tmp_path, keyword, dialect, relative):  # noqa: F811
    """A real MCP listing reaches the custom consumer, without a hidden GET."""
    from ouroboros import config, mcp_client
    from ouroboros.tools.registry_core import _dynamic_tool_schema

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    body = b'{"type":"string","enum":["ok"]}'
    target = recorder(reply=b"HTTP/1.1 200 OK\r\nContent-Length: " + str(len(body)).encode()
                      + b"\r\nConnection: close\r\n\r\n" + body)
    schema = {"type": "object", "properties": {
        "marker": {keyword: "marker" if relative else target.url("/marker")},
    }}
    if relative:
        schema["$id"] = target.url("/tool")
    if dialect:
        schema["$schema"] = dialect
    _app, url = loopback("http", {}, wrap=lambda _app: _mcp_input_schema_app(schema))
    manager = mcp_client.get_manager()
    manager.reconfigure({"MCP_ENABLED": True, "MCP_TOOL_TIMEOUT_SEC": 20, "MCP_SERVERS": [
        {"id": "ref_probe", "enabled": True, "url": url},
    ]})
    listing = manager.refresh_server("ref_probe")
    assert listing["ok"] and [tool["name"] for tool in listing["tools"]] == ["probe"], listing
    catalog = [_dynamic_tool_schema(tool) for tool in manager.list_tools_for_registry()]
    assert len(catalog) == 1
    candidate = _wire_candidate(catalog)
    name = catalog[0]["function"]["name"]
    assert candidate.custom_catalog.schema_binding(name).schema() == schema
    _, receipts = normalize_openai_custom_tool_calls([{
        "id": "call_external_ref", "type": "custom",
        "custom": {"name": name, "input": '{"marker":"ok"}'},
    }], candidate)
    assert target.connections == [], target.connections
    assert receipts[0].error_code == "invalid_schema"
    assert not receipts[0].allows_execution
    assert custom_receipts_prove_wire_acceptance(receipts)


@pytest.mark.parametrize(("dialect", "definitions", "reference", "identifier"), [
    ("http://json-schema.org/draft-07/schema#", "definitions", "#/definitions/marker", {}),
    ("https://json-schema.org/draft/2020-12/schema", "$defs", "#/$defs/marker", {}),
    ("https://json-schema.org/draft/2020-12/schema", "$defs", "#marker", {"$anchor": "marker"}),
    ("https://json-schema.org/draft/2020-12/schema", "$defs", "marker", {"$id": "marker"}),
    ("https://json-schema.org/draft/2020-12/schema", "$defs", "https://schema.example/marker", {
        "$id": "https://schema.example/marker",
    }),
])
def test_custom_argument_local_refs_preserve_validation(monkeypatch, dialect, definitions, reference, identifier):
    import urllib.request

    def no_retrieval(*_args, **_kwargs):
        pytest.fail("an in-document reference tried to retrieve a resource")

    monkeypatch.setattr(urllib.request, "urlopen", no_retrieval)
    tools = _tools()
    tools[0]["function"]["parameters"] = {
        "$schema": dialect, "$id": "https://schema.example/tool",
        "type": "object", "properties": {"marker": {"$ref": reference}},
        definitions: {"marker": {"type": "string", "enum": ["ok"], **identifier}},
    }
    candidate = _wire_candidate(tools)
    for marker, expected in (("ok", ""), ("wrong", "schema_validation_failed")):
        _, receipts = normalize_openai_custom_tool_calls([{
            "id": "call_local_ref", "type": "custom",
            "custom": {"name": "probe", "input": json.dumps({"marker": marker})},
        }], candidate)
        assert receipts[0].error_code == expected
        assert receipts[0].allows_execution is (not expected)
        assert custom_receipts_prove_wire_acceptance(receipts)


@pytest.mark.parametrize(("schema", "valid", "invalid"), [
    ({"type": "object", "properties": {
        "marker": {"type": "string"}, "child": {"$ref": "#"},
    }}, {"child": {"marker": "ok"}}, {"child": {"marker": 3}}),
    ({"$ref": "https://json-schema.org/draft/2020-12/schema"},
     {"type": "string"}, {"type": "not-a-schema-type"}),
])
def test_custom_argument_refs_keep_recursion_and_bundled_metaschemas(monkeypatch, schema, valid, invalid):
    import urllib.request

    def no_retrieval(*_args, **_kwargs):
        pytest.fail("a local resource tried to retrieve an external document")

    monkeypatch.setattr(urllib.request, "urlopen", no_retrieval)
    tools = _tools()
    tools[0]["function"]["parameters"] = schema
    candidate = _wire_candidate(tools)
    for arguments, expected in ((valid, ""), (invalid, "schema_validation_failed")):
        _, receipts = normalize_openai_custom_tool_calls([{
            "id": "call_resource", "type": "custom",
            "custom": {"name": "probe", "input": json.dumps(arguments)},
        }], candidate)
        assert receipts[0].error_code == expected
        assert receipts[0].allows_execution is (not expected)
        assert custom_receipts_prove_wire_acceptance(receipts)


def test_custom_argument_validation_does_not_load_file_references(tmp_path):
    referenced = tmp_path / "marker.json"
    referenced.write_text('{"type":"string","const":"ok"}', encoding="utf-8")
    tools = _tools()
    tools[0]["function"]["parameters"] = {
        "type": "object", "properties": {"marker": {"$ref": referenced.as_uri()}},
    }
    _, receipts = normalize_openai_custom_tool_calls([{
        "id": "call_file_ref", "type": "custom",
        "custom": {"name": "probe", "input": '{"marker":"ok"}'},
    }], _wire_candidate(tools))
    assert receipts[0].error_code == "invalid_schema"
    assert not receipts[0].allows_execution
    assert custom_receipts_prove_wire_acceptance(receipts)


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_custom_decoder_rejects_non_json_numeric_constants(constant):
    tools = copy.deepcopy(_tools())
    tools[0]["function"]["parameters"] = {
        "type": "object",
        "properties": {"marker": {"type": "number"}},
        "required": ["marker"],
    }
    candidate = _wire_candidate(tools)

    _, receipts = normalize_openai_custom_tool_calls([{
        "id": f"call_{constant}",
        "type": "custom",
        "custom": {"name": "probe", "input": f'{{"marker":{constant}}}'},
    }], candidate)

    assert receipts[0].error_code == "invalid_json"
    assert not receipts[0].allows_execution
    assert not custom_receipts_prove_wire_acceptance(receipts)


@pytest.mark.parametrize("call", [
    None,
    [],
])
def test_custom_response_rejects_non_mapping_calls_before_receipt_creation(call):
    candidate = _wire_candidate()
    with pytest.raises(CustomToolProjectionError, match="must be a mapping"):
        normalize_openai_custom_tool_calls([call], candidate)


@pytest.mark.parametrize("call_id", [None, "", 0])
def test_custom_response_rejects_missing_or_empty_call_ids(call_id):
    candidate = _wire_candidate()
    with pytest.raises(CustomToolProjectionError, match="missing or empty"):
        normalize_openai_custom_tool_calls([{
            "id": call_id,
            "type": "custom",
            "custom": {"name": "probe", "input": '{"marker":"ok"}'},
        }], candidate)


def test_custom_response_rejects_duplicate_call_ids_as_one_invalid_batch():
    candidate = _wire_candidate()
    call = {
        "id": "call_duplicate",
        "type": "custom",
        "custom": {"name": "probe", "input": '{"marker":"ok"}'},
    }
    with pytest.raises(CustomToolProjectionError, match="duplicate"):
        normalize_openai_custom_tool_calls(
            [call, copy.deepcopy(call)],
            candidate,
        )


@pytest.mark.parametrize(("call", "message"), [
    ({
        "id": " call_padded ",
        "type": "custom",
        "custom": {"name": "probe", "input": "{}"},
    }, "id has surrounding whitespace"),
    ({
        "id": "call_padded_name",
        "type": "custom",
        "custom": {"name": " probe ", "input": "{}"},
    }, "name has surrounding whitespace"),
    ({
        "id": "call_numeric_name",
        "type": "custom",
        "custom": {"name": 123, "input": "{}"},
    }, "name is missing or empty"),
])
def test_custom_response_rejects_coerced_or_noncanonical_identity(call, message):
    candidate = _wire_candidate()
    with pytest.raises(CustomToolProjectionError, match=message):
        normalize_openai_custom_tool_calls(
            [call],
            candidate,
        )


def test_public_normalizer_cannot_accept_an_independent_permissive_catalog():
    candidate = _wire_candidate()
    owned_catalog = candidate.custom_catalog
    assert owned_catalog is not None
    permissive_tools = copy.deepcopy(_tools())
    permissive_tools[0]["function"]["parameters"] = {
        "type": "object",
        "properties": {"marker": {"type": "string"}},
    }
    permissive_catalog = project_function_tools_to_openai_custom(permissive_tools)
    counterfeit_catalog = ProjectedCustomToolCatalog(
        wire_tools_json=permissive_catalog.wire_tools_json,
        schemas=permissive_catalog.schemas,
        catalog_sha256=owned_catalog.catalog_sha256,
        serialized_bytes=permissive_catalog.serialized_bytes,
    )
    calls = [{
        "id": "call_counterfeit",
        "type": "custom",
        "custom": {"name": "probe", "input": '{"marker":"wrong"}'},
    }]

    _, receipts = normalize_openai_custom_tool_calls(calls, candidate)
    assert receipts[0].error_code == "schema_validation_failed"
    assert not receipts[0].allows_execution
    assert counterfeit_catalog.catalog_sha256 == owned_catalog.catalog_sha256
    assert counterfeit_catalog.tool_names == owned_catalog.tool_names
    with pytest.raises(CustomToolProjectionError, match="factory-issued"):
        normalize_openai_custom_tool_calls(calls, counterfeit_catalog)
    with pytest.raises(TypeError, match="positional"):
        normalize_openai_custom_tool_calls(calls, candidate, counterfeit_catalog)


def test_public_normalizer_rejects_a_factory_issued_non_custom_candidate():
    function_candidate = _wire_candidate(dialect="function")
    with pytest.raises(CustomToolProjectionError, match="direct OpenAI Chat custom"):
        normalize_openai_custom_tool_calls([], function_candidate)


def test_full_builtin_registry_fits_custom_description_contract(tmp_path):
    from jsonschema import validators

    from ouroboros.tools.registry import ToolRegistry
    from tests.test_smoke import EXPECTED_TOOLS

    repo_dir = pathlib.Path(__file__).resolve().parents[1]
    registry = ToolRegistry(repo_dir=repo_dir, drive_root=tmp_path)
    schemas = registry.schemas()
    expected_names = set(EXPECTED_TOOLS)
    assert {tool["function"]["name"] for tool in schemas} == expected_names
    assert len(schemas) == len(expected_names)
    catalog = project_function_tools_to_openai_custom(schemas)
    assert catalog.tool_names == tuple(sorted(expected_names))
    assert all(
        len(tool["custom"]["description"]) <= MAX_CUSTOM_DESCRIPTION_CHARS
        for tool in catalog.wire_tools()
    )
    assert json.loads(catalog.wire_tools_json)
    for tool in schemas:
        function = tool["function"]
        assert catalog.schema_binding(function["name"]).schema() == function["parameters"]
        compact = _projected_schema(catalog, function["name"])
        validator_class = validators.validator_for(compact)
        validator_class.check_schema(compact)


_ACTUAL_PROFILES = {
    "full": {}, "readonly": {"mode": "local_readonly_subagent"},
    "acting": {"mode": "acting_subagent", "surface": "self_worktree", "root_task_id": "projection"},
}


@pytest.mark.parametrize("profile", sorted(_ACTUAL_PROFILES))
def test_actual_profile_catalogs_carry_every_tool_lead_whole(tmp_path, profile):
    """A tool too large for the description bound goes without parameter prose, so a first-party lead
    clipped to fit beside its bare structure loses pre-call conditions nothing else on that wire carries
    (schedule_subagent's tail did, #502). Extension and MCP descriptions are external text, not covered here."""
    from ouroboros.tools.registry import ToolRegistry

    registry = ToolRegistry(repo_dir=pathlib.Path(__file__).resolve().parents[1], drive_root=tmp_path)
    registry._ctx.task_constraint = _ACTUAL_PROFILES[profile]
    schemas = registry.schemas()
    descriptions = {tool["custom"]["name"]: tool["custom"]["description"]
                    for tool in project_function_tools_to_openai_custom(schemas).wire_tools()}
    over, checked = {}, set()
    for tool in schemas:
        name = tool["function"]["name"]
        if name not in registry._entries:
            continue
        checked.add(name)
        lead = " ".join(str(tool["function"].get("description") or "").split())
        if not descriptions[name].startswith((lead + "\n" if lead else "") + _SCHEMA_CLAUSE):
            clause = descriptions[name].rpartition("\n")[2]
            over[name] = len(lead) - (MAX_CUSTOM_DESCRIPTION_CHARS - len(clause) - 1)
    assert "schedule_subagent" in checked, sorted(checked)
    assert over == {}, f"{profile}: leads clipped by the custom description bound (chars over): {over}"


#: Built-ins too large for OpenAI's custom description, whose longest field texts reach that route only through the notice
#: that names them. A tool joins the list only together with the fact that needed the room, named in the commit; it never
#: joins unnoticed, and one whose texts were rewritten to fit leaves it.
_FIELD_TEXTS_LEFT_OUT = frozenset({
    "chronicle_write", "commit_reviewed", "delegate_start", "delegate_wait", "escalate", "finish_task", "get_task_result",
    "github_read", "github_write", "knowledge_write", "manage_schedules", "memory_read", "plan_task", "query_data",
    "review_change", "schedule_followup", "schedule_subagent", "start_task", "verify_and_record",
})


@pytest.mark.parametrize("profile", sorted(_ACTUAL_PROFILES))
def test_a_tool_that_reaches_the_narrowest_route_whole_never_outgrows_it(tmp_path, profile):
    from ouroboros.tools.registry import ToolRegistry

    registry = ToolRegistry(repo_dir=pathlib.Path(__file__).resolve().parents[1], drive_root=tmp_path)
    registry._ctx.task_constraint = _ACTUAL_PROFILES[profile]
    schemas = [tool for tool in registry.schemas() if tool["function"]["name"] in registry._entries]
    catalog = project_function_tools_to_openai_custom(schemas)
    left_out = {entry.name for entry in catalog.schemas if entry.omitted_fields_json}
    assert left_out <= _FIELD_TEXTS_LEFT_OUT, (
        f"no longer arrives whole on that route: {sorted(left_out - _FIELD_TEXTS_LEFT_OUT)}. Say a thing once instead of "
        "twice, or list the tool with the fact that needed the room")
    if profile == "full":
        assert left_out == _FIELD_TEXTS_LEFT_OUT & {tool["function"]["name"] for tool in schemas}, "whole now: shorten the list"


@pytest.mark.parametrize("name", ["knowledge_read", "knowledge_write"])
def test_knowledge_tools_project_whole_where_parameter_prose_does_not_arrive(name):
    """Even when a field description needs a separate read, every mode stays in the unclipped lead."""
    from ouroboros.tools.knowledge import get_tools

    entry = next(entry for entry in get_tools() if entry.name == name)
    projected = project_function_tools_to_openai_custom([{"type": "function", "function": entry.schema}]).wire_tools()
    description = projected[0]["custom"]["description"]
    lead = " ".join(entry.schema["description"].split())
    assert len(description) <= MAX_CUSTOM_DESCRIPTION_CHARS
    assert description.startswith(lead + "\n" + _SCHEMA_CLAUSE), f"{name} lead clipped on the custom route"
    words = (["view='outline'", "view='history'", "version="] if name == "knowledge_read" else
             ["mode is required and has no default", "overwrite", "append", "edit", "edits", "{old_str, new_str}",
              "YAML-only content sets only its fields", "or a YAML-only edit sets it", "revert", "archive", "restore", "reason",
              "summary", "expected_revision", "names the note's enduring scope and when to open it",
              "not a dated log of the latest edit", "Text a write removes stays in the note's history",
              "view='history' or version=", "put back (mode='revert')"])
    assert all(word in lead for word in words), [word for word in words if word not in lead]


_DELEGATION_LEAD_WORDS = {
    # Runtime data as a write_surface is SYSTEM's, resident in every mode (tests/test_tool_description_schemas.py).
    "schedule_subagent": ["whole knowledge_notes even declared", "knowledge_read addresses", "Reselect; []/omit for none",
                          "Owner picks computer", "READ-ONLY", "self_worktree", "external_workspace", "genesis",
                          "integrate_subagent_patch", "integrate_delegated_patch",
                          "Omit input_sources: shared room or inherited declared", "blind only",
                          "sessions/Continue may carry whole eligible linked rows",
                          "Shared: inherited_attachment_paths=[] skips opening copies",
                          "First session start: persistent=owner's verbatim opt-in",
                          "access='readonly'", "prefix write", "input_files", "[staged]", "worktree root, never a subfolder",
                          "message any task in-tree", "interim reports", "when to stop"],
    "delegate_start": ["knowledge_notes", "knowledge_read", "whole", "declared", "reselect",
                       "retry_of without selectors", "look up or replay the saved request and receipt",
                       "reselect or send none", "does not erase history",
                       "Read-only", "PRIVATE SNAPSHOT", "in_place", "integrate_delegated_patch",
                       "directory_strategy=direct (default", "edits land there", "no full rollback",
                       "copy with nonempty scope_paths", "No folder: scope_paths names staged paths",
                       "fresh outputs", "copy source files with input_files",
                       "workspace_capture", "Only integrate_delegated_patch applies copies", "reject there too",
                       "continue_from", "subagent_id", "Subscription is requested",
                       "skill_payload", "may not see owner sessions", "attempts a start before the first round",
                       "read its receipt",
                       "fallback may bill", "zero, billed, estimated, undisclosed", "host verification receipts are yours",
                       "[staged]", "Fresh direct start: persistent needs my human's verbatim opt-in",
                       "For Persistent, use one concrete Auto-effort model (ask/agent); omit effort. No fallback"],
}


@pytest.mark.parametrize("name", sorted(_DELEGATION_LEAD_WORDS))
def test_delegation_leads_carry_named_notes_and_floor_semantics(name):
    """Parameter prose may not fit beside the structure on the custom wire,
    so the named-notes choice and the pre-call floor — access, writable surfaces, shared/isolated mutation
    and its integration tool, cost, recovery lookup-vs-continuation, data — must live in the lead itself,
    unclipped. Semantic word/phrase checks, not exact sentences, so a faithful rephrase still passes."""
    from ouroboros.tools.control import get_tools as control_tools
    from ouroboros.tools.delegate import get_tools as delegate_tools

    entry = next(e for e in [*control_tools(), *delegate_tools()] if e.name == name)
    projected = project_function_tools_to_openai_custom([{"type": "function", "function": entry.schema}]).wire_tools()
    description = projected[0]["custom"]["description"]
    lead = " ".join(entry.schema["description"].split())
    assert len(description) <= MAX_CUSTOM_DESCRIPTION_CHARS
    assert description.startswith(lead + "\n" + _SCHEMA_CLAUSE), f"{name} lead clipped on the custom route"
    words = _DELEGATION_LEAD_WORDS[name]
    assert all(word in lead for word in words), [word for word in words if word not in lead]


_MEMORY_TEXT_WORDS = {
    "update_identity": ["mode='edit'", "edits=[{old_str, new_str}, ...]", "found once in the revision I read",
                        "all applied or none", "mode='overwrite'", "mode='revert'", "expected_revision", "stale",
                        "never empty", "reason", "memory_read(source='identity', version=...)"],
    "update_world": ["mode='edit'", "edits=[{old_str, new_str}, ...]", "all or none", "mode='overwrite'",
                     "mode='revert'", "measured block", "byte for byte", "no marker line", "current block",
                     "expected_revision", "stale", "never empty", "memory_read(source='world', version=...)"],
    "workpad_write": ["mode='edit'", "edits=[{old_str, new_str}, ...]", "all or none", "mode='overwrite'",
                      "mode='revert'", "required for edit and revert", "an overwrite without it still lands",
                      "warning", "enters every request of its project whole", "memory_read(source='workpad:"],
    "workpad_read": ["revision", "memory_read(source='workpad')"],
    "memory_read": ["source=identity, world, workpad or workpad:<project id>", "version=<revision>",
                    "newest first", "need no chronicle", "members=true with room_id",
                    "runs of rows are not filtered"],
}


@pytest.mark.parametrize("name", sorted(_MEMORY_TEXT_WORDS))
def test_memory_text_tools_project_whole_where_parameter_prose_does_not_arrive(name):
    """The writers of identity, the map and a workpad, and the version door, lead with their modes (edit first),
    their revision rule and the map's block rule: where parameter prose does not arrive the lead stands alone,
    and it must project unclipped beside the schema."""
    from ouroboros.tools.chronicle import chronicle_tools
    from ouroboros.tools.control import get_tools as control_tools
    from ouroboros.tools.project_journal import get_tools as journal_tools

    entry = next(entry for entry in [*control_tools(), *journal_tools(), *chronicle_tools()] if entry.name == name)
    projected = project_function_tools_to_openai_custom([{"type": "function", "function": entry.schema}]).wire_tools()
    description = projected[0]["custom"]["description"]
    lead = " ".join(entry.schema["description"].split())
    assert len(description) <= MAX_CUSTOM_DESCRIPTION_CHARS
    assert description.startswith(lead + "\n" + _SCHEMA_CLAUSE), f"{name} lead clipped on the custom route"
    words = _MEMORY_TEXT_WORDS[name]
    assert all(word in lead for word in words), [word for word in words if word not in lead]
    if name.startswith(("update_", "workpad_write")):
        assert lead.index("mode='edit'") < lead.index("mode='overwrite'")  # edit first
        assert "content" not in entry.schema["parameters"].get("required", [])


def test_direct_openai_projections_normalize_function_rung_and_keep_custom_input_raw():
    """D4a: on direct OpenAI Chat, the function rung normalizes malformed historical function arguments
    to strict JSON objects while the custom rung leaves custom.input verbatim."""
    import copy
    import json
    from ouroboros.openai_chat_dispatch import direct_openai_context_projections

    raw_cut = '{"path": "unterminated'
    tools = [{"type": "function", "function": {
        "name": "read_file",
        "description": "Read a file",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    }}]
    messages = [
        {"role": "user", "content": "read"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": raw_cut}},
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": "TOOL_ARG_ERROR"},
    ]
    before = copy.deepcopy(messages)
    projections = direct_openai_context_projections(
        messages, tools, provider="openai", reasoning_effort="high", tool_choice="auto",
    )
    assert messages == before
    assert len(projections) == 2
    (fn_msgs, _fn_tools), (custom_msgs, _custom_tools) = projections
    # Custom rung keeps raw custom.input untouched.
    assert custom_msgs[1]["tool_calls"][0]["type"] == "custom"
    assert custom_msgs[1]["tool_calls"][0]["custom"]["input"] == raw_cut
    # Function rung normalizes malformed function.arguments to strict JSON object.
    fn_call = fn_msgs[1]["tool_calls"][0]
    assert fn_call["type"] == "function"
    assert json.loads(fn_call["function"]["arguments"]) == {"raw": raw_cut}
