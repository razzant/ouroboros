"""A server's guide: its author's opening in every map, the whole text with the first thing the work gets from it.

The real registry, MCP manager, loader and tool batch over a fake transport; no server or model is called.
"""

from __future__ import annotations

import json

import pytest

from ouroboros.text_sentences import opening_paragraphs
from ouroboros.tool_connections import catalog_weights, connection_views
from ouroboros.tool_policy import initial_tool_schemas
from tests._tool_result_delivery_shared import measured_fit
from tests.test_tool_connections import GITLAB, _isolate_manager, _servers, registry  # noqa: F401 -- fixtures

RULE = "Start from certified dashboards. Say so when none covers the question."
TRAP = "NEVER rename a chart with update_chart: it wipes the chart's settings."
GUIDE = f"Charts server\n\n{RULE}\n\nFor changes:\n- {TRAP}\n- Make the requester an owner."
READER = 'list_available_tools(namespace="mcp_gitlab")'


def _with_guide(guide, *, server="gitlab"):
    """Two servers with the same tools, ``slack`` pinned to every task's start; ``server`` sends the guide."""
    rows = [{"_server_instructions": guide}, *GITLAB[1:]]
    _servers(listing={"gitlab": GITLAB[1:], "slack": GITLAB[1:], server: rows})


@pytest.fixture
def batch(registry, tmp_path, monkeypatch):  # noqa: F811
    """``run(*(name, arguments), fit=None)``: one reply's calls through the real batch; returns its tool rows."""
    from ouroboros import loop as loop_module
    from ouroboros import safety
    from ouroboros.loop_tool_execution import StatefulToolExecutor, handle_tool_calls
    from ouroboros.tools.tool_result import ToolResult

    monkeypatch.setattr(safety, "check_safety", lambda *_a, **_k: (True, ""))
    state = {"messages": [], "trace": {"tool_calls": []}, "sent": [], "fail": set(), "n": 0}

    async def transport(_cfg, name, args, _timeout):
        state["sent"].append(name)
        failed = name in state["fail"]
        return ToolResult(status="error" if failed else "ok", code="MCP_ERROR" if failed else "OK", text=f"{name}: 42 charts")

    def run(*calls, fit=None):
        from ouroboros.mcp_client import get_manager

        get_manager()._async_call_tool = transport
        if "resident" not in state:
            state["resident"] = initial_tool_schemas(registry)
            loop_module._setup_dynamic_tools(registry, state["resident"], [], gateway=True)
        tool_calls = []
        for name, arguments in calls:
            state["n"] += 1
            tool_calls.append({"id": f"c{state['n']}", "type": "function",
                               "function": {"name": name, "arguments": json.dumps(arguments)}})
        messages, start = state["messages"], len(state["messages"]) + 1
        messages.append({"role": "assistant", "content": "", "tool_calls": tool_calls})
        registry._ctx.messages = messages
        (tmp_path / "logs").mkdir(exist_ok=True)
        handle_tool_calls(tool_calls, registry, tmp_path / "logs", "task", StatefulToolExecutor(), messages, state["trace"],
                          lambda _text: None, fit_candidate=fit, tool_schemas=state["resident"])
        return [row["content"] for row in messages[start:] if row["role"] == "tool"]

    run.state = state
    return run


def _call(tool, server="gitlab", **arguments):
    return "call_tool", {"name": f"mcp_{server}__{tool}", "arguments": arguments}


@pytest.mark.parametrize("text,opening", [
    (GUIDE, f"Charts server\n\n{RULE}"),
    ("One paragraph. It has no blank line.\nOnly a new line.", "One paragraph. It has no blank line.\nOnly a new line."),
    ("# Title\r\n\r\nFirst rule.\r\n \r\nThe rest.", "# Title\r\n\r\nFirst rule."),
    ("No stop anywhere\n\nnor here", "No stop anywhere\n\nnor here"),
    ("Use e.g. ids. They are numbers.\n\nMore.", "Use e.g. ids. They are numbers."),
    ("", ""),
], ids=["label-first", "one-paragraph", "heading-crlf", "no-sentence", "abbreviation", "empty"])
def test_an_opening_ends_where_its_author_left_a_line_after_a_sentence(text, opening):
    assert opening_paragraphs(text) == opening


def test_every_map_shows_the_opening_and_names_the_reader_of_the_rest(registry):  # noqa: F811
    _with_guide(GUIDE)
    main, nano = connection_views(registry, helper=False)
    helper, _ = connection_views(registry, helper=True)
    voice, voice_nano = connection_views(registry, helper=False, voice=True)
    weight = catalog_weights()["servers"]["gitlab"]["map_tokens"]
    for text in (main, nano, helper, voice, voice_nano):
        assert f"Server instructions: Charts server {RULE} (They go on:" in text and f"Before a first change there, read it with {READER}" in text
        assert TRAP not in text
    # What its author changes behind the opening moves no byte of any map: the provider's cache holds.
    _with_guide(GUIDE + "\n- One more rule." * 50)
    assert connection_views(registry, helper=False) == (main, nano)
    assert connection_views(registry, helper=True)[0] == helper
    assert catalog_weights()["servers"]["gitlab"]["map_tokens"] == weight


@pytest.mark.parametrize("why", ["one-paragraph", "schemas-from-the-start", "one-schema-from-the-start", "no-reader"])
def test_a_guide_nothing_would_bring_stands_whole(registry, batch, monkeypatch, why):  # noqa: F811
    """Whole as before, on one line and without an address: a guide of one paragraph, one whose server the work calls
    without opening anything, and one this actor could not read otherwise. No door then brings a second copy."""
    guide = f"{RULE} {TRAP}" if why == "one-paragraph" else GUIDE
    server = "slack" if why == "schemas-from-the-start" else "gitlab"
    _with_guide(guide, server=server)
    if why == "one-schema-from-the-start":
        monkeypatch.setenv("OUROBOROS_STANDING_TOOLS", "mcp_gitlab__create_issue")
    if why == "no-reader":
        registry._ctx.task_contract = {"disabled_tools": ["list_available_tools"]}
    main, _nano = connection_views(registry, helper=False)
    helper, _ = connection_views(registry, helper=True)
    for text in (main, helper):
        assert f"Server instructions: {' '.join(guide.split())}\n" in text + "\n" and "They go on" not in text
    batch.state["messages"].append({"role": "system", "content": [{"type": "text", "text": main}]})
    assert not any(TRAP in row for row in batch(_call("create_issue", server, title="T"), ("enable_tools", {"tools": f"mcp_{server}"})))


def test_the_whole_guide_comes_once_with_the_schemas_and_again_after_a_fold(registry, batch):  # noqa: F811
    _with_guide(GUIDE)
    [first] = batch(("enable_tools", {"tools": "mcp_gitlab__create_issue"}))
    assert first.index("Issue title") < first.index(GUIDE) and "untrusted external data" in first  # its own lines, labelled
    [second] = batch(("enable_tools", {"tools": "mcp_gitlab__get_merge_request"}))
    [answer] = batch(_call("create_issue", title="T"))
    assert "Call schemas" in second and "42 charts" in answer and TRAP not in second + answer
    batch.state["messages"].clear()  # the work folded those rows away
    [again] = batch(_call("create_issue", title="T"))
    assert again.count(GUIDE) == 1


@pytest.mark.parametrize("first", ["answer", "error"])
def test_a_blind_first_call_runs_and_the_guide_follows_its_answer_once(registry, batch, first):  # noqa: F811
    """A third of the recorded first calls opened nothing. The call is sent; the guide follows the server's first
    answer, a refusal too, so a rule deep in it is known before the next step. Of several calls in one reply one
    carries it, and the tool's own words stay readable apart from it."""
    _with_guide(GUIDE)
    batch.state["fail"] = {"get_merge_request"} if first == "error" else set()
    one, two = batch(_call("get_merge_request"), _call("create_issue", title="T"))
    assert sorted(batch.state["sent"]) == ["create_issue", "get_merge_request"]
    assert one.index("42 charts") < one.index(GUIDE) and "42 charts" in two and TRAP not in two
    from ouroboros.artifacts import read_actor_source_bytes, task_id_for_artifacts

    clean = batch.state["trace"]["tool_calls"][0]["producer_source_ref"]
    kept = read_actor_source_bytes(registry._ctx.drive_root, task_id_for_artifacts(registry._ctx), clean)
    assert b"42 charts" in kept and TRAP.encode() not in kept
    assert TRAP not in batch(_call("create_issue", title="U"))[0]


def test_a_rule_behind_a_servers_own_gateway_is_known_before_the_first_change(batch):
    """A server can show only its transport, a search and a call tool, and keep its real tools behind them, so the work
    never opens their schemas. The whole guide comes with the first answer, here of the server's own search: the rule
    against a harmful rename stands in the request that writes the change."""
    schema = {"type": "object", "properties": {"name": {"type": "string"}, "arguments": {"type": "object"}}}
    _servers(listing={"slack": GITLAB[1:], "gitlab": [{"_server_instructions": GUIDE},
             {"name": "search_tools", "description": "Search for tools.", "input_schema": schema},
             {"name": "call_tool", "description": "Call a tool by name.", "input_schema": schema}]})
    [found] = batch(_call("search_tools", name="rename a chart"))
    assert batch.state["sent"] == ["search_tools"] and found.count(TRAP) == 1
    assert any(TRAP in str(row.get("content")) for row in batch.state["messages"]), "in view of the next step"
    [changed] = batch(_call("call_tool", name="update_chart_metadata", arguments={"id": 7}))
    assert batch.state["sent"] == ["search_tools", "call_tool"] and TRAP not in changed


def test_a_listing_brings_the_guide_in_its_own_lines_and_no_other_door_repeats_it(batch):
    _with_guide(GUIDE)
    listing, answer = batch(("list_available_tools", {"namespace": "mcp_gitlab"}), _call("create_issue", title="T"))
    assert listing.count(GUIDE) == 1 and "[not loaded]" in listing
    assert "42 charts" in answer and TRAP not in answer


def test_a_window_without_room_shows_the_answer_as_without_a_guide(batch):
    """The tool's own answer comes first: where the guide does not fit beside the whole batch, nothing is cut for it
    and the map still names its reader."""
    _with_guide(GUIDE + "\n- Another rule of this server." * 2_000)
    probe = []
    [wide] = batch(_call("create_issue", title="T"), fit=measured_fit(window=1_000_000, reserve=1_000, calls=probe))
    assert TRAP in wide
    batch.state["messages"].clear()
    [tight] = batch(_call("create_issue", title="T"), fit=measured_fit(
        window=probe[0]["estimated_input_tokens"] + 500, reserve=1_000))
    assert "42 charts" in tight and TRAP not in tight and "RESULT_VIEW_JSON=" not in tight


def test_a_server_this_actor_may_not_call_tells_nothing(registry, batch):  # noqa: F811
    _with_guide(GUIDE)
    registry._ctx.task_contract = {"allowed_resources": {"network": False}}
    [refused] = batch(_call("create_issue", title="T"))
    assert batch.state["sent"] == [] and TRAP not in refused and RULE not in refused
