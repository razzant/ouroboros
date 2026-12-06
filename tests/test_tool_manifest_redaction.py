"""Full-result redaction precedes preview clipping in every manifest writer."""

import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros.loop_tool_execution import _execute_single_tool, _make_timeout_result, tool_timeout_text
from ouroboros.tools.tool_result import ToolResult
from ouroboros.utils import sanitize_tool_result_for_log, truncate_for_log


@pytest.mark.parametrize(("shape", "writer"), [
    ("url", "argument_error"),
    ("url", "timeout"),
    ("assignment", "tool_error"),
])
def test_manifest_redacts_full_result_before_url_or_assignment_boundary(tmp_path, writer, shape):
    canary = "CANARY42"  # synthetic; deliberately shorter than literal-secret threshold
    before, after = ((" postgres://operator:", "@database.invalid/example\n") if shape == "url"
                     else (" password=", "LongerOpaqueSecret7890\n"))
    # An argument error repeats no name that is no bare token; the text it does carry beyond its own words is the
    # tool's catalog description (a skill's or MCP server's prose), so that is where this writer's value is placed.
    catalog = {"name": "probe", "description": "\0", "parameters": {"type": "object", "properties": {}}}
    tools = SimpleNamespace(CODE_TOOLS=set(), _ctx=SimpleNamespace(task_metadata={}),
        execute_result=lambda *_a: ToolResult(status="error", code="EXECUTOR_ERROR", text=injected),
        callable_rows=lambda _namespace: (),  # no gateway door is callable
        get_schema_by_name=lambda _name: {"type": "function", "function": catalog} if writer == "argument_error" else None,
        policy_hidden_reason=lambda _name: None)
    logs = tmp_path / "logs"
    logs.mkdir()
    call = {"id": "tc", "function": {"name": "probe", "arguments": "{" if writer == "argument_error" else "{}"}}
    if writer == "argument_error":
        prefix = _execute_single_tool(tools, call, logs, "task")["result"].partition("\0")[0]
    else:
        prefix = "" if writer == "tool_error" else tool_timeout_text("probe", 5, "\0").partition("\0")[0]
    injected = "x" * (300 - len(prefix) - len(before) - len(canary)) + before + canary + after + "z" * 800
    catalog["description"] = injected
    if writer == "timeout":
        result = _make_timeout_result("probe", "tc", False, {"function": {"arguments": "{}"}},
                                      logs, 5, task_id="task", reset_msg=injected)
    else:
        result = _execute_single_tool(tools, call, logs, "task")
    raw = result["result"]
    assert raw[292:300] == canary
    # The old composition loses either the URL terminator or the rest of the value.
    assert canary in sanitize_tool_result_for_log(truncate_for_log(raw, 600))
    manifest = json.loads(Path(result["trace_ref"]["manifest_ref"]["path"]).read_text(encoding="utf-8"))
    assert manifest["error_preview"] == truncate_for_log(sanitize_tool_result_for_log(raw), 600)
    assert canary not in manifest["error_preview"]
    assert manifest["tool_code"] == {"argument_error": "TOOL_ARG_ERROR", "tool_error": "EXECUTOR_ERROR",
                                      "timeout": "TOOL_TIMEOUT"}[writer]
    with gzip.open(manifest["full_payload_ref"]["path"], "rt", encoding="utf-8") as source:
        assert canary not in json.load(source)["result"]
